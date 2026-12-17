"""
Synthetic benchmark for the Diagnostic Agent (diagnostic_agent/diagnose.py):
fake static fires with a known fault, made as messy as a real firing would
be, and how often the diagnoser names the right fault.

Each case takes a design and injects one fault class (or none) at a random,
moderate size, and on top of it, as nuisances the diagnoser is NOT told:

  - burn rate x N(1, 3%)            (propellant batch)
  - every size + N(0, 0.1 mm), throat + N(0, 0.05 mm)  (casting, machining;
                                     design_agent/robustness.py)
  - load cell / transducer lag      (first-order, 15 ms)
  - noise 1% of peak, 200 Hz sampling, random start time

The diagnoser sees the design as designed and the "measured" curve, once
with thrust and pressure and once with thrust only. A case counts as right
when its verdict names the injected fault (or "burn rate offset only" for a
no-fault case), top-2 when the injected fault is the best or second-best
fault hypothesis, and the fitted size error is reported for right cases.

Usage:
    python scripts/diagnostic_benchmark.py --out-dir docs/diagnostic [--seed 0]
"""
import argparse
import json
import multiprocessing
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from design_agent.robustness import Tolerances, perturb
from diagnostic_agent.diagnose import describe_faults, diagnose
from diagnostic_agent.faults import inhibited_segments, simulate_faulted
from simulator_bridge.detailed import as_stack

# Designs from match_curve runs on K950 and L851 (docs/explain/).
DESIGNS = {
    'K950 stack (Finocyl-Finocyl-BATES)': {
        'diameter': 0.0655, 'throat': 0.023, 'exit': 0.0405, 'segments': [
            {'type': 'Finocyl', 'length': 0.159, 'coreDiameter': 0.019, 'numFins': 4,
             'finWidth': 0.005, 'finLength': 0.0095, 'inhibitedEnds': 0},
            {'type': 'Finocyl', 'length': 0.079, 'coreDiameter': 0.0305, 'numFins': 5,
             'finWidth': 0.0065, 'finLength': 0.007, 'inhibitedEnds': 2},
            {'type': 'BATES', 'length': 0.155, 'coreDiameter': 0.04, 'inhibitedEnds': 1}]},
    'K950 Finocyl': {'diameter': 0.091, 'length': 0.248, 'coreDiameter': 0.044, 'numFins': 6,
                     'finWidth': 0.011, 'finLength': 0.0095, 'throat': 0.0255, 'exit': 0.062,
                     'inhibitedEnds': 1},
    'L851 BATES': {'diameter': 0.1305, 'length': 0.184, 'coreDiameter': 0.065,
                   'throat': 0.0175, 'exit': 0.0555, 'inhibitedEnds': 0},
}
FAULT_CLASSES = ['none', 'throat_erosion', 'throat_scale', 'nozzle_efficiency', 'core_scale',
                 'inhibitor_failure']


def draw_fault(kind, params, rng):
    def either(a, b):  # below or above nominal
        return rng.uniform(*a) if rng.random() < 0.5 else rng.uniform(*b)
    if kind == 'none':
        return {}
    if kind == 'throat_erosion':
        return {'throat_erosion': rng.uniform(4e-11, 1.5e-10)}
    if kind == 'throat_scale':
        return {'throat_scale': either((0.90, 0.95), (1.05, 1.10))}
    if kind == 'nozzle_efficiency':
        return {'nozzle_efficiency': rng.uniform(0.85, 0.93)}
    if kind == 'core_scale':
        return {'core_scale': either((0.93, 0.97), (1.03, 1.07))}
    if kind == 'inhibitor_failure':
        segs = inhibited_segments(params)
        return {'inhibitor_failure': int(rng.choice(segs))} if segs else None
    raise ValueError(kind)


def fake_firing(params, fault, rng, tol=Tolerances(), lag=0.015, noise=0.01, rate=200):
    built = perturb(as_stack(params), rng, tol)
    faults = dict(fault, burn_rate=float(rng.normal(1, tol.burn_rate_sd)))
    sim = simulate_faulted(built, faults)
    t = np.arange(0, sim['time'][-1] + 0.2, 1 / rate)
    out = {'time': t + rng.uniform(0.1, 0.5)}
    for key in ('thrust', 'pressure'):
        y = np.interp(t, sim['time'], sim[key], right=0)
        a = 1 - np.exp(-1 / (rate * lag))  # first-order sensor lag
        f = np.empty_like(y)
        acc = 0.0
        for i, v in enumerate(y):
            acc += a * (v - acc)
            f[i] = acc
        out[key] = f + rng.normal(0, noise * y.max(), len(y))
    return out, faults


def score(case, d):
    want = case['fault'] or 'burn rate offset only'
    faults = [h['fault'] for h in d['ranked'] if h['fault']]
    order = list(dict.fromkeys(faults))
    best = d['ranked'][0]
    out = {'verdict': d['verdict'], 'right': d['verdict'] == want,
           'top2': (want == 'burn rate offset only' and d['verdict'] == want)
           or want in order[:2],
           'best': describe_faults(best['faults']), 'misfit': best['misfit']['total']}
    if out['right'] and case['fault'] and case['fault'] != 'inhibitor_failure':
        true = case['injected'][case['fault']]
        got = best['faults'].get(case['fault'])
        out['size_error'] = (got - true) / true if got is not None and true else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--out-dir', default='outputs/diagnostic')
    ap.add_argument('--no-thrust-only', action='store_true')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    cases = []
    for dname, params in DESIGNS.items():
        for kind in FAULT_CLASSES:
            fault = draw_fault(kind, params, rng)
            if fault is None:
                continue
            meas, injected = fake_firing(params, fault, rng)
            cases.append({'design': dname, 'fault': None if kind == 'none' else kind,
                          'injected': injected, 'measured': meas})
    pool = multiprocessing.Pool(args.workers) if args.workers > 1 else None
    results = []
    try:
        for i, c in enumerate(cases):
            row = {'design': c['design'], 'fault': c['fault'] or 'none',
                   'injected': describe_faults(c['injected'])}
            modes = [('with_pressure', c['measured'])]
            if not args.no_thrust_only:
                modes.append(('thrust_only', {**c['measured'], 'pressure': None}))
            for mode, meas in modes:
                t0 = time.time()
                d = diagnose(DESIGNS[c['design']], meas, pool)
                row[mode] = {**score(c, d), 'seconds': time.time() - t0}
            results.append(row)
            print(f"[{i + 1}/{len(cases)}] {row['design']}: {row['injected']} -> "
                  + ', '.join(f"{m}: {row[m]['verdict']} ({'right' if row[m]['right'] else 'WRONG'})"
                              for m, _ in modes), flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'benchmark.json'), 'w') as f:
        json.dump(results, f, indent=1, default=float)
    with open(os.path.join(args.out_dir, 'benchmark.md'), 'w') as f:
        f.write(report(results))
    print(report(results))


def report(results) -> str:
    modes = [m for m in ('with_pressure', 'thrust_only') if m in results[0]]
    lines = ['# Diagnostic Agent: synthetic benchmark', '',
             'Fake firings with one known fault plus unknown burn rate spread (3%), size '
             'tolerances (0.1 mm, throat 0.05 mm), 15 ms sensor lag and 1% noise '
             '(scripts/diagnostic_benchmark.py). Right = the verdict names the injected fault '
             '("burn rate offset only" for no fault); top-2 = it is among the two best fault '
             'hypotheses.', '']
    for m in modes:
        n = len(results)
        right = sum(r[m]['right'] for r in results)
        top2 = sum(r[m]['top2'] for r in results)
        sizes = [abs(r[m]['size_error']) for r in results if r[m].get('size_error') is not None]
        lines.append(f"**{m.replace('_', ' ')}**: {right}/{n} right, {top2}/{n} top-2"
                     + (f", median fitted size error {np.median(sizes):.0%}" if sizes else '')
                     + f", {np.mean([r[m]['seconds'] for r in results]):.0f} s per diagnosis.")
        lines.append('')
    lines += ['| design | injected | ' + ' | '.join(m.replace('_', ' ') for m in modes) + ' |',
              '|---|---|' + '---|' * len(modes)]
    for r in results:
        cells = [f"{r[m]['verdict']} {'(right)' if r[m]['right'] else '(wrong)'}" for m in modes]
        lines.append(f"| {r['design']} | {r['injected']} | " + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
