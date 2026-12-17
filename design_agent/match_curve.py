"""
Finds the grain design whose thrust curve best matches any target thrust
curve, for all four grain types and for mixed grain stacks (segments of
different types in one motor, design_agent/stacks.py), scored by curve_matching.thrust_match()
(absolute thrust: normalized RMSE plus impulse and burn time error).

Nothing here depends on the target: impulse, burn time and thrust level all
come from the curve itself, so the same run works for a K950, a G-class
datasheet curve or a test-fire log.

The surrogates only predict scalars, so the search works on real simulated
curves in two stages:

  1. Library screen. Every curve saved from the Latin hypercube runs
     (data/raw/<grain>_sweep_lhs_curves.jsonl and the _holdout file, ~5,500
     per grain) is scored against the target. This takes seconds and needs
     no surrogate. Designs whose simulation raised an alert other than the
     tail-off flow-separation warning, that fail the structural checks
     (structural_tools/casing.py, same --case-wall-mm etc. options) or that
     exceed --max-pressure are not eligible.
  2. Refinement. The best --refine eligible library designs per grain are
     each refined with Nelder-Mead on the real simulator over the grain's
     continuous dimensions (fin and point counts stay fixed), minimizing the
     same match error plus search_multigrain.py's penalties for alerts,
     pressure overshoot and negative structural margin. Each evaluation is a
     full simulation, so this is capped at --refine-evals per start.
     --refine 0 skips it.

Mixed grain stacks are screened from the stack library
(data/raw/stack_library.jsonl, scripts/generate_stack_library.py: every 2-
and 3-segment layout of BATES, Finocyl and Star, each segment with 0-2
inhibited ends), exactly like the single grains; stage 2 is the same
refinement. --stack-layouts limits the layouts, e.g. --stack-layouts
Star-BATES-BATES Finocyl-BATES. A layout the library does not have (say a
4-segment one) is screened with --stack-samples Latin hypercube designs
simulated on the spot instead. --no-stacks turns stacks off. The stack
envelope for refinement and on-the-spot sampling is set with --diameter-mm,
--stack-segment-l-d, --stack-max-l-d, --stack-throat-frac and
--stack-exit-ratio.

Size: every design's shape is independent of its size (all lengths are
ratios to the grain diameter), and motor curves scale exactly with size
(simulator_bridge/scaling.py). So each library curve and each sampled stack
is first scaled to the target's impulse, keeping the diameter inside
--diameter-mm (default 18-250 mm, F to N), before it is scored. One set of
60-100 mm sweeps therefore covers any target from F to N, and a smaller case
(e.g. --diameter-mm 30 36) just narrows how far designs can be scaled.

The libraries record which propellant they were simulated with
(simulator_bridge/provenance.py). If that is not the simulator's current
propellant, the library is screened as usual but its --resim-stale best
curves are re-simulated with the current propellant and re-scored before
any pick is made, so every reported curve comes from the current simulator.

Usage:
    python design_agent/match_curve.py --target-csv data/k950_target_curve.csv
    python design_agent/match_curve.py --target-csv my_curve.csv --grains Star BATES \\
        --max-pressure 6e6 --refine 2 --refine-evals 60 --plot outputs/match.png
"""
import argparse
import contextlib
import io
import csv
import functools
import json
import math
import multiprocessing
import dataclasses
import os
import sys
import time
import warnings
from functools import partial

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import design_agent.search_multigrain as sm
import design_agent.stacks as stacks
from design_agent import buildable, curve_search, robustness
from simulator_bridge import physics, propellants
from design_agent.curve_matching import PEAK_WEIGHT_ENV, describe_match, thrust_match
from simulator_bridge.motor_class import (DIAMETER_WINDOW, add_class_args, class_of,
                                          diameter_window_from_args)
from simulator_bridge.propellants import (add_propellant_arg, apply_propellant_arg, library_dir,
                                          resolve, set_propellant)
from simulator_bridge.provenance import current_propellant, sweep_propellant
from simulator_bridge.scaling import clip_scale, scale_for_impulse, scale_params
from structural_tools.casing import add_structural_args, case_spec_from_args, check_structure

warnings.filterwarnings('ignore', category=RuntimeWarning, module='motorlib')

RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'data', 'raw')
# Added to the refinement objective when a simulation raises, so the
# optimizer backs away from geometries motorlib cannot run.
SIM_FAIL_PENALTY = 10.0


# --- Encoders: wrapper params -> optimizer vector, the inverses of
# search_multigrain's decoders. Integer dimensions are encoded at the middle
# of their [n, n + 1) interval. ---

def encode_bates(p):
    d, t = p['diameter'], p['throat']
    return [d, p['length'] / d, p['coreDiameter'] / d, t / d, p['exit'] / t,
            p.get('inhibitedEnds', 0) + 0.5]


def encode_finocyl(p):
    d, core, n, t = p['diameter'], p['coreDiameter'], p['numFins'], p['throat']
    return [d, p['length'] / d, core / d, n + 0.5,
            p['finLength'] / ((d - core) / 2), p['finWidth'] / (math.pi * core / n),
            t / d, p['exit'] / t, p.get('inhibitedEnds', 0) + 0.5]


def encode_hybrid(p):
    d, core, n, t = p['diameter'], p['finocylCoreDiameter'], p['numFins'], p['throat']
    return [d, p['finocylLength'] / d, core / d, n + 0.5,
            p['finLength'] / ((d - core) / 2), p['finWidth'] / (math.pi * core / n),
            p['batesLength'] / d, p['batesCoreDiameter'] / d, t / d, p['exit'] / t]


def encode_star(p):
    d, pl, t = p['diameter'], p['pointLength'], p['throat']
    return [d, p['length'] / d, p['numPoints'] + 0.5, pl / (d / 2), p['pointWidth'] / pl,
            t / d, p['exit'] / t, p.get('inhibitedEnds', 0) + 0.5]


ENCODERS = {'BATES': encode_bates, 'Finocyl': encode_finocyl,
            'Hybrid': encode_hybrid, 'Star': encode_star}


class GrainSpace:
    """A single grain type in the interface refine() uses (StackSpace has
    the same one), with the diameter searched over diameter_window. Holds
    only plain values, so it pickles to worker processes."""

    def __init__(self, name, diameter_window=DIAMETER_WINDOW):
        self.name = name
        self.diameter_window = tuple(diameter_window)

    @property
    def bounds(self):
        return sm.GRAINS[self.name].search_bounds(self.diameter_window)

    def __getattr__(self, attr):
        if attr in ('integer_dims', 'decode', 'simulate'):
            return getattr(sm.GRAINS[self.name], attr)
        raise AttributeError(attr)

    def encode(self, params):
        return ENCODERS[self.name](params)


def fmt_params(params: dict) -> str:
    return stacks.fmt_stack(params) if 'segments' in params else sm.fmt_params(params)


def read_target(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return (np.array([float(r['time']) for r in rows]),
            np.array([float(r['thrust']) for r in rows]))


def load_library(grain_name: str) -> list:
    """Shallow copies of the cached library entries, so scoring can add keys.
    The library is the active propellant's, or KNSB's if it has none (its
    best designs are then re-simulated with the active propellant)."""
    return [dict(e) for e in _load_library(grain_name, current_propellant())]


@functools.lru_cache(maxsize=None)
def _load_library(grain_name: str, propellant: str) -> tuple:
    """Every successful LHS simulation for a grain (training and holdout
    files), as dicts with params, scalar outputs, alerts, the full curve and
    the propellant it was simulated with."""
    grain = sm.GRAINS[grain_name]
    param_names = list(grain.decode(np.mean(grain.bounds, axis=1)))
    entries = []
    for suffix in ('', '_holdout'):
        stem = os.path.join(library_dir(), f'{grain_name.lower()}_sweep_lhs{suffix}')
        if not os.path.exists(stem + '.csv'):  # no library for this propellant yet
            stem = os.path.join(RAW_DIR, f'{grain_name.lower()}_sweep_lhs{suffix}')
        if not os.path.exists(stem + '.csv'):
            continue
        propellant = sweep_propellant(stem + '.csv')
        with open(stem + '.csv') as f:
            rows = {r['sample_id']: r for r in csv.DictReader(f) if r['success'] == 'True'}
        with open(stem + '_curves.jsonl') as f:
            for line in f:
                c = json.loads(line)
                r = rows.get(str(c['sample_id']))
                if r is None:
                    continue
                params = {k: int(float(r[k])) if k in ('numFins', 'numPoints', 'inhibitedEnds')
                          else float(r[k])
                          for k in param_names if k in r}
                params.setdefault('inhibitedEnds', 0)  # sweeps before inhibited ends
                entries.append({
                    'source': f"lhs{suffix or ''}#{c['sample_id']}", 'params': params,
                    'propellant': propellant,
                    'peak_pressure': float(r['peak_pressure']),
                    'alerts': [a for a in r['alerts'].split('; ') if a],
                    'time': c['time'], 'thrust': c['thrust']})
    return tuple(entries)


def constraint_penalty(params, alerts, peak_pressure, max_pressure, case_spec):
    """search_multigrain.py's penalties, so a refined design can't trade a
    better curve for an alert, a pressure overshoot or a failed case."""
    s = sm.FLAG_PENALTY if sm.is_flagged(alerts) else 0.0
    if max_pressure is not None and peak_pressure > max_pressure:
        s += 5.0 * (peak_pressure - max_pressure) / max_pressure
    if case_spec is not None:
        s += 5.0 * max(0.0, -check_structure(params, peak_pressure, case_spec)['min_margin'])
    return s


def curve_impulse(time, thrust) -> float:
    t, f = np.asarray(time, dtype=float), np.asarray(thrust, dtype=float)
    return float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(t)))


def size_to_target(e, target_impulse, diameter_window):
    """The same design scaled so its impulse is the target's (as close as
    diameter_window allows). Exact: curves are self-similar in size
    (simulator_bridge/scaling.py), so this needs no simulation. Pressure,
    Kn and alerts do not change with size."""
    d = e['params']['diameter']
    s = clip_scale(scale_for_impulse(curve_impulse(e['time'], e['thrust']), target_impulse),
                   d, diameter_window)
    if not math.isfinite(s) or abs(s - 1) < 1e-12:
        return e
    return {**e, 'params': scale_params(e['params'], s),
            'time': [t * s for t in e['time']], 'thrust': [f * s * s for f in e['thrust']],
            'source': f"{e['source']} x{s:.3f}"}


def score_entry(e, target_time, target_thrust, max_pressure, case_spec, sizing=None):
    """sizing = (target_impulse, diameter_window) first scales the design to
    the target's impulse (size_to_target)."""
    if sizing is not None:
        e = size_to_target(e, *sizing)
    e['match'] = thrust_match(e['time'], e['thrust'], target_time, target_thrust)
    e['penalty'] = constraint_penalty(e['params'], e['alerts'], e['peak_pressure'],
                                      max_pressure, case_spec)
    return e


def _rank(entries):
    return sorted(entries, key=lambda e: (e['penalty'] > 0, e['match']['match_error']))


def simulate_entry(job):
    """(space, params, source) -> library-style entry from a real simulation,
    or None if motorlib raised."""
    space, params, source = job
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    try:
        sim = space.simulate(params)
    except Exception:
        return None
    return {'source': source, 'params': params, 'propellant': current_propellant(),
            'peak_pressure': sim['peak_pressure'], 'alerts': sim['alerts'],
            'time': sim['time'], 'thrust': sim['thrust']}


def screen(grain_name, target_time, target_thrust, max_pressure, case_spec,
           pool=None, resim_stale=15, sizing=None):
    scored = [score_entry(e, target_time, target_thrust, max_pressure, case_spec, sizing)
              for e in load_library(grain_name)]
    ranked = _rank(scored)
    stale = [e for e in ranked if e['propellant'] != current_propellant()]
    if stale:
        print(f"  {grain_name}: {len(stale)} library curves were simulated with "
              f"{stale[0]['propellant']}, not {current_propellant()}; re-simulating the "
              f"best {min(resim_stale, len(stale))} with {current_propellant()} "
              f"(regenerate the sweep to fix this for good)", flush=True)
        jobs = [(GrainSpace(grain_name), e['params'], e['source'] + ' resim')
                for e in stale[:resim_stale]]
        fresh = (pool.map(simulate_entry, jobs) if pool else list(map(simulate_entry, jobs)))
        current = [e for e in ranked if e['propellant'] == current_propellant()]
        ranked = _rank(current + [score_entry(e, target_time, target_thrust, max_pressure,
                                              case_spec, sizing)
                                  for e in fresh if e is not None])
    return ranked


def load_stack_library(path: str = None) -> dict:
    """{layout name: [library-style entries]} from the active propellant's
    stack library (KNSB's if it has none), or {}."""
    if path is None:
        path = os.path.join(library_dir(), 'stack_library.jsonl')
        if not os.path.exists(path):
            path = os.path.join(RAW_DIR, 'stack_library.jsonl')
    return _load_stack_library(path)


@functools.lru_cache(maxsize=4)
def _load_stack_library(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    propellant = sweep_propellant(path)
    out = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get('success'):
                continue
            out.setdefault(r['layout'], []).append({
                'source': f"stacklib#{r['sample_id'].split('#')[-1]}", 'params': r['params'],
                'propellant': propellant, 'peak_pressure': r['peak_pressure'],
                'alerts': r['alerts'], 'time': r['time'], 'thrust': r['thrust']})
    return out


def screen_stack(space, n_samples, seed, target_time, target_thrust, max_pressure,
                 case_spec, pool=None, sizing=None, resim_stale=15):
    """Stage 1 for a stack layout: its stack-library shapes, or if the
    library has none, n_samples Latin hypercube shapes simulated now; each
    sized to the target impulse. Returns (ranked, what)."""
    layout = '-'.join(space.layout)
    library = load_stack_library().get(layout)
    if library:
        entries = [score_entry(dict(e), target_time, target_thrust, max_pressure, case_spec,
                               sizing) for e in library]
        ranked = _rank(entries)
        stale = [e for e in ranked if e['propellant'] != current_propellant()]
        if stale:
            jobs = [(space, e['params'], e['source'] + ' resim') for e in stale[:resim_stale]]
            fresh = pool.map(simulate_entry, jobs) if pool else list(map(simulate_entry, jobs))
            ranked = _rank([e for e in ranked if e['propellant'] == current_propellant()]
                           + [score_entry(e, target_time, target_thrust, max_pressure,
                                          case_spec, sizing) for e in fresh if e is not None])
        return ranked, 'library shapes'
    jobs = [(space, p, f'stack-lhs#{i}') for i, p in enumerate(space.sample(n_samples, seed))]
    sims = pool.map(simulate_entry, jobs) if pool else list(map(simulate_entry, jobs))
    return _rank([score_entry(e, target_time, target_thrust, max_pressure, case_spec, sizing)
                  for e in sims if e is not None]), 'sampled shapes'



def refine(start: dict, grain, target_time, target_thrust, max_pressure, case_spec,
           max_evals):
    """Nelder-Mead on the real simulator from one library design, over the
    continuous dimensions of `grain` (a GrainSpace or stacks.StackSpace)."""
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    x0 = np.array(grain.encode(start['params']), dtype=float)
    free = [i for i in range(len(x0)) if i not in grain.integer_dims]
    lo, hi = np.array(grain.bounds).T
    best = {'objective': math.inf}

    def full(z):
        x = x0.copy()
        x[free] = np.clip(z, lo[free], hi[free])
        return x

    def objective(z):
        params = grain.decode(full(z))
        try:
            sim = grain.simulate(params)
            m = thrust_match(sim['time'], sim['thrust'], target_time, target_thrust)
        except Exception:
            return SIM_FAIL_PENALTY
        pen = constraint_penalty(params, sim['alerts'], sim['peak_pressure'],
                                 max_pressure, case_spec)
        obj = m['match_error'] + pen
        if obj < best['objective']:
            best.update(objective=obj, params=params, match=m, penalty=pen,
                        alerts=sim['alerts'], peak_pressure=sim['peak_pressure'],
                        time=sim['time'], thrust=sim['thrust'])
        return obj

    t0 = time.time()
    res = minimize(objective, x0[free], method='Nelder-Mead',
                   bounds=list(zip(lo[free], hi[free])),
                   options={'maxfev': max_evals, 'xatol': 1e-6, 'fatol': 1e-5})
    if 'params' not in best:
        return None
    best.update(source=f"refined from {start['source']}", evals=res.nfev,
                seconds=time.time() - t0)
    return best


def fmt_entry(e: dict) -> str:
    status = '' if e['penalty'] == 0 else f"  PENALIZED (+{e['penalty']:.4f})"
    return (f"{describe_match(e['match'])}  class {class_of(e['match']['impulse'])}  "
            f"peak_pressure={e['peak_pressure'] / 1e6:.2f}MPa"
            f"{status}\n      [{e['source']}] {fmt_params(e['params'])}")


def plot_matches(picks, target_time, target_thrust, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(target_time, target_thrust, 'k-', lw=2.5, label='Target')
    for name, e in picks.items():
        ax.plot(e['time'], e['thrust'], lw=1.5,
                label=f"{name} (error {e['match']['match_error']:.3f})")
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Thrust (N)')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


def build_parser(target_required: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument('--target-csv', required=target_required,
                        help='CSV with the target thrust curve (columns: time, thrust)')
    parser.add_argument('--grains', nargs='+', default=list(sm.GRAINS), choices=list(sm.GRAINS))
    parser.add_argument('--max-pressure', type=float, default=None)
    parser.add_argument('--top', type=int, default=3, help='library designs to list per grain')
    parser.add_argument('--refine', type=int, default=1,
                        help='best eligible library designs per grain to refine (0 = none)')
    parser.add_argument('--refine-evals', type=int, default=40,
                        help='real simulations per refinement')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument('--plot', default=None, help='save target vs best-per-grain plot here')
    parser.add_argument('--save-json', default=None)
    parser.add_argument('--resim-stale', type=int, default=15,
                        help='library curves per grain to re-simulate when the library was '
                             'made with another propellant')
    parser.add_argument('--stack-layouts', nargs='+', default=None,
                        help='stack layouts, head end first, e.g. Finocyl-BATES '
                             'Star-BATES-BATES (default: every layout in the stack library, '
                             'or every 2- and 3-segment layout without one)')
    parser.add_argument('--stack-samples', type=int, default=48,
                        help='shapes simulated on the spot for a layout the stack library '
                             'does not have')
    parser.add_argument('--no-stacks', action='store_true')
    parser.add_argument('--surrogate-samples', type=int, default=20000,
                        help='shapes the whole-curve model scores per grain type for its '
                             'global search (0 = off; design_agent/curve_search.py)')
    parser.add_argument('--surrogate-designs', type=int, default=4,
                        help='best whole-curve-model designs per grain type to simulate')
    parser.add_argument('--refine-stacks', type=int, default=3,
                        help='refine only the best this many stack layouts')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--explain', default=None, metavar='DIR',
                        help='explain the final design from simulator runs (why its curve has '
                             'its shape, what drives it, why it beat the others, why it is not '
                             'closer) and write report.md, facts.json, explain.png to DIR '
                             '(design_agent/explain.py)')
    parser.add_argument('--peak-weight', type=float, default=None,
                        help='weight of |peak thrust error| in the score (default 0)')
    physics.add_physics_args(parser)
    buildable.add_build_args(parser)
    parser.add_argument('--build-top', type=int, default=3,
                        help='best designs to make buildable versions of')
    robustness.add_robustness_args(parser)
    add_structural_args(parser)
    add_class_args(parser)
    add_propellant_arg(parser, multiple=True)
    parser.add_argument('--propellant-finalists', type=int, default=2,
                        help='with several --propellant: how many of the best-screening '
                             'propellants get the full search with refinement')
    stacks.add_envelope_args(parser)
    return parser


def prepare(args):
    """(case_spec, spaces) for parsed args; sets args.diameter_window."""
    apply_propellant_arg(args)  # before any worker process starts
    physics.apply_physics_args(args)
    if args.peak_weight is not None:
        os.environ[PEAK_WEIGHT_ENV] = str(args.peak_weight)
    case_spec = case_spec_from_args(args)
    args.diameter_window = diameter_window_from_args(args)
    envelope = stacks.envelope_from_args(args, args.diameter_window)
    if args.no_stacks:
        layouts = []
    elif args.stack_layouts:
        layouts = [stacks.parse_layout(l) for l in args.stack_layouts]
    else:
        layouts = ([stacks.parse_layout(l) for l in sorted(load_stack_library())]
                   or stacks.default_layouts((2, 3)))
    spaces = {name: GrainSpace(name, args.diameter_window) for name in args.grains}
    spaces.update({s.name: s for s in (stacks.StackSpace(l, envelope) for l in layouts)})
    return case_spec, spaces


def _run_with(args, case_spec, spaces, propellant: str, quiet: bool = False):
    """run() with one propellant, in a fresh worker pool (workers read the
    propellant when they start)."""
    set_propellant(propellant)
    pool = multiprocessing.Pool(args.workers) if args.workers > 1 else None
    try:
        if quiet:
            with contextlib.redirect_stdout(io.StringIO()):
                return run(args, case_spec, spaces, pool)
        return run(args, case_spec, spaces, pool)
    finally:
        if pool:
            pool.close()
            pool.join()


def compare_propellants(args, case_spec, spaces):
    """Several --propellant: screen the libraries with each (no refinement,
    fast), then run the full search for the --propellant-finalists best and
    report which propellant matches the target best. The propellant stays a
    choice among those given: list only what the team can make."""
    names = list(dict.fromkeys(resolve(p) for p in args.propellant))
    screen_args = argparse.Namespace(**{**vars(args), 'refine': 0, 'plot': None,
                                        'save_json': None, 'explain': None})
    print(f"Comparing {len(names)} propellants: {', '.join(names)}")
    screened = {}
    for name in names:
        t0 = time.time()
        picks = _run_with(screen_args, case_spec, spaces, name, quiet=True)
        if picks:
            best = min(picks, key=lambda n: picks[n]['match']['match_error'])
            screened[name] = (picks[best]['match']['match_error'], best)
            print(f"  {name:<28} library best {screened[name][0]:.4f} ({best}), "
                  f"{time.time() - t0:.0f}s", flush=True)
        else:
            print(f"  {name:<28} no eligible design", flush=True)
    finalists = sorted(screened, key=lambda n: screened[n][0])[:max(1, args.propellant_finalists)]
    final = {}
    for name in finalists:
        print(f"\n##### Full search with {name} #####")
        run_args = argparse.Namespace(**vars(args))
        if len(finalists) > 1:
            for key in ('plot', 'save_json', 'explain'):
                if getattr(args, key):
                    stem, ext = os.path.splitext(getattr(args, key))
                    setattr(run_args, key, f"{stem}_{name}{ext}")
        picks = _run_with(run_args, case_spec, spaces, name)
        if picks:
            best = min(picks, key=lambda n: picks[n]['match']['match_error'])
            final[name] = (picks[best], best)
    print("\n=== Best match per propellant (lower error is better) ===")
    for name in sorted(screened, key=lambda n: final[n][0]['match']['match_error']
                       if n in final else 9 + screened[n][0]):
        if name in final:
            e, best = final[name]
            print(f"  {name:<28} {e['match']['match_error']:.4f}  {best}  (full search)")
        else:
            print(f"  {name:<28} {screened[name][0]:.4f}  {screened[name][1]}  "
                  f"(library only)")
    if final:
        winner = min(final, key=lambda n: final[n][0]['match']['match_error'])
        print(f"\nBest propellant for this curve: {winner} ({final[winner][1]})")
    return final


def main():
    args = build_parser().parse_args()
    case_spec, spaces = prepare(args)
    if args.propellant and len(args.propellant) > 1:
        compare_propellants(args, case_spec, spaces)
        return
    _run_with(args, case_spec, spaces, propellants.active_name())


def run(args, case_spec, spaces, pool):

    target_time, target_thrust = read_target(args.target_csv)
    ref = thrust_match(target_time, target_thrust, target_time, target_thrust)
    print(f"Propellant: {current_propellant()}")
    print(f"Target {args.target_csv}: impulse {ref['target_impulse']:.0f}Ns, "
          f"burn time {ref['target_burn_time']:.2f}s, "
          f"average thrust {ref['target_avg_thrust']:.0f}N, peak {target_thrust.max():.0f}N, "
          f"class {class_of(ref['target_impulse'])}")
    lo, hi = args.diameter_window
    print(f"Grain diameter {lo * 1000:.0f}-{hi * 1000:.0f}mm; every design is sized to the "
          f"target impulse within it")
    if args.motor_class and args.motor_class != class_of(ref['target_impulse']):
        print(f"Note: --motor-class {args.motor_class} ignored, the target curve is class "
              f"{class_of(ref['target_impulse'])}")
    sizing = (ref['target_impulse'], args.diameter_window)

    picks, eligible_by_grain, results = {}, {}, []
    for name, space in spaces.items():
        t0 = time.time()
        if isinstance(space, stacks.StackSpace):
            ranked, what = screen_stack(space, args.stack_samples, args.seed, target_time,
                                        target_thrust, args.max_pressure, case_spec, pool,
                                        sizing, args.resim_stale)
        else:
            ranked = screen(name, target_time, target_thrust, args.max_pressure, case_spec,
                            pool, args.resim_stale, sizing)
            what = 'library curves'
            if args.surrogate_samples > 0:
                proposals = curve_search.propose(
                    space, target_time, target_thrust, propellants.active_name(),
                    args.surrogate_samples, args.surrogate_designs, args.max_pressure, args.seed)
                if proposals:
                    jobs = [(space, p['params'], f'curve-model#{i}')
                            for i, p in enumerate(proposals)]
                    sims = pool.map(simulate_entry, jobs) if pool else list(map(simulate_entry, jobs))
                    found = [score_entry(e, target_time, target_thrust, args.max_pressure,
                                         case_spec, sizing) for e in sims if e is not None]
                    ranked = _rank(ranked + found)
                    what += f' + {len(found)} whole-curve-model designs'
        eligible = eligible_by_grain[name] = [e for e in ranked if e['penalty'] == 0]
        print(f"\n=== {name}: {len(ranked)} {what}, {len(eligible)} eligible, "
              f"{time.time() - t0:.1f}s ===", flush=True)
        for i, e in enumerate(eligible[:args.top], 1):
            print(f"  {i}. {fmt_entry(e)}")
        if eligible:
            picks[name] = eligible[0]
            results.append({'grain': name, 'stage': 'library', **eligible[0]})

    if args.refine > 0 and picks:
        stack_names = sorted((n for n in picks if n.startswith(stacks.STACK_PREFIX)),
                             key=lambda n: picks[n]['match']['match_error'])
        to_refine = [n for n in picks if not n.startswith(stacks.STACK_PREFIX)]
        to_refine += stack_names[:args.refine_stacks]
        jobs = [(name, e) for name in to_refine for e in eligible_by_grain[name][:args.refine]]
        print(f"\nRefining {len(jobs)} design(s) on the real simulator "
              f"({args.refine_evals} simulations each)...", flush=True)
        work = [partial(refine, e, spaces[name], target_time, target_thrust,
                        args.max_pressure, case_spec, args.refine_evals) for name, e in jobs]
        refined = pool.map(_call, work, chunksize=1) if pool else [w() for w in work]
        for (name, start), r in zip(jobs, refined):
            if r is None:
                print(f"  {name}: refinement failed (every simulation raised)")
                continue
            gain = start['match']['match_error'] - r['match']['match_error']
            print(f"  {name}: {fmt_entry(r)}\n      {r['evals']} sims, {r['seconds']:.0f}s, "
                  f"error {start['match']['match_error']:.4f} -> {r['match']['match_error']:.4f}"
                  f" ({gain:+.4f})")
            results.append({'grain': name, 'stage': 'refined', **r})
            if r['penalty'] == 0 and r['match']['match_error'] < picks[name]['match']['match_error']:
                picks[name] = r

    if not picks:
        print("\nNo eligible design for any grain type.")
        return {}
    print("\n=== Best match per grain type (lower error is better) ===")
    for name, e in sorted(picks.items(), key=lambda kv: kv[1]['match']['match_error']):
        print(f"  {name:<8} {fmt_entry(e)}")
    best_name = min(picks, key=lambda n: picks[n]['match']['match_error'])
    print(f"\nBest grain type or stack for this curve: {best_name}")

    final_name, final = best_name, picks[best_name]
    build = buildable.build_spec_from_args(args)
    if build is not None:
        ranked_names = sorted(picks, key=lambda n: picks[n]['match']['match_error'])[:args.build_top]
        names, starts = [], []
        for n in ranked_names:
            for v in buildable.variants(picks[n]['params'], build):
                names.append(n)
                starts.append(v)
        if build.grain_diameters:
            # A catalogue diameter moves the design off its best shape, so
            # re-tune the shape on the real simulator with the diameter
            # held at the catalogue size, then snap again.
            print(f"\nRe-tuning {len(starts)} design(s) at catalogue diameters "
                  f"({args.refine_evals} simulations each)...", flush=True)
            work = [partial(refine, {'params': v, 'source': picks[n]['source']},
                            _fixed_diameter(spaces[n], v['diameter']), target_time,
                            target_thrust, args.max_pressure, case_spec, args.refine_evals)
                    for n, v in zip(names, starts)]
            tuned = pool.map(_call, work, chunksize=1) if pool else [w() for w in work]
            starts = [buildable.snap(r['params'], build) if r else v
                      for r, v in zip(tuned, starts)]
        jobs = [(spaces[n], v, f"{picks[n]['source']} buildable") for n, v in zip(names, starts)]
        sims = pool.map(simulate_entry, jobs) if pool else list(map(simulate_entry, jobs))
        built = {}
        for n, e in zip(names, sims):
            if e is None:
                continue
            e = score_entry(e, target_time, target_thrust, args.max_pressure, case_spec)
            if n not in built or _rank([e, built[n]])[0] is e:
                built[n] = e
        print("\n=== Buildable versions: sizes snapped to makeable values and re-simulated "
              "(design_agent/buildable.py) ===")
        for n in ranked_names:
            if n in built:
                e = built[n]
                print(f"  {n:<8} {fmt_entry(e)}\n      was {picks[n]['match']['match_error']:.4f}"
                      f" before snapping{'  (BREAKS A LIMIT)' if e['penalty'] > 0 else ''}")
                results.append({'grain': n, 'stage': 'buildable', **e})
        ok = [n for n in built if built[n]['penalty'] == 0]
        if ok:
            final_name = min(ok, key=lambda n: built[n]['match']['match_error'])
            final = built[final_name]
            print(f"\nBest buildable design: {final_name} "
                  f"(error {final['match']['match_error']:.4f})")

    bands = None
    if args.mc_runs > 0:
        print(f"\n=== Error bands for {final_name}: {args.mc_runs} simulations with random "
              f"burn rate and size variation (design_agent/robustness.py) ===", flush=True)
        runs = robustness.monte_carlo(spaces[final_name], final['params'], args.mc_runs, pool,
                                      robustness.tolerances_from_args(args), args.seed)
        if runs:
            bands = robustness.summarize(runs, is_bad=lambda r: constraint_penalty(
                r['params'], r['alerts'], r['peak_pressure'], args.max_pressure, case_spec) > 0)
            errs = [thrust_match(r['time'], r['thrust'], target_time, target_thrust)['match_error']
                    for r in runs]
            bands['match_error'] = dict(zip(('p5', 'p50', 'p95'), np.percentile(errs, [5, 50, 95])))
            print('  ' + robustness.describe(bands))
            print(f"  match error {bands['match_error']['p50']:.3f} (90% within "
                  f"{bands['match_error']['p5']:.3f}-{bands['match_error']['p95']:.3f})")
            results.append({'grain': final_name, 'stage': 'error_bands',
                            **{k: (v.tolist() if hasattr(v, 'tolist') else v)
                               for k, v in bands.items()}})

    if args.plot:
        plot_matches(picks, target_time, target_thrust, args.plot)
        if bands is not None:
            plot_bands(final_name, final, bands, target_time, target_thrust,
                       os.path.splitext(args.plot)[0] + '_bands.png')
    if args.save_json:
        with open(args.save_json, 'w') as f:
            json.dump(results, f, default=float)
        print(f"Saved results to {args.save_json}")
    if args.explain:
        from design_agent import explain
        print(f"\n=== Explaining {final_name} (design_agent/explain.py) ===", flush=True)
        facts = explain.explain_design(
            final['params'], (target_time, target_thrust), results, final_name,
            args.max_pressure, case_spec, args.refine_evals, out_dir=args.explain,
            name=final_name, space=spaces[final_name], pool=pool)
        print(facts['report'])
        print(f"Saved explanation to {args.explain}/report.md, facts.json, explain.png")
    return picks


def _call(fn):
    return fn()


def _fixed_diameter(space, diameter):
    """The same design space with the grain diameter held at one value."""
    if isinstance(space, stacks.StackSpace):
        return dataclasses.replace(space, envelope=dataclasses.replace(
            space.envelope, diameter=(diameter, diameter)))
    return GrainSpace(space.name, (diameter, diameter))


def plot_bands(name, e, bands, target_time, target_thrust, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.fill_between(bands['time'], bands['thrust_p5'], bands['thrust_p95'], alpha=.3,
                    label='90% of built motors')
    ax.plot(e['time'], e['thrust'], label=f"{name} as designed")
    ax.plot(target_time, target_thrust, 'k--', label='target')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('thrust (N)')
    ax.grid(alpha=.3)
    ax.legend()
    ax.set_title(f"Error band: {bands['n']} runs, burn rate and size variation")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Saved error band plot to {path}")


if __name__ == '__main__':
    main()
