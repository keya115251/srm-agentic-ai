"""
Diagnostic Agent, first layer: given a design and a measured curve from its
static fire (thrust, and chamber pressure if the stand logs it), rank which
fault best explains the difference between the measurement and the design's
simulation.

Each hypothesis is a fault model (diagnostic_agent/faults.py) fitted to the
measurement on the real simulator:

  nominal                 the design as simulated, nothing fitted
  burn rate only          burn rate scale fitted (KNSB's rate depends on
                          the batch, so this is the baseline every fault
                          has to beat)
  burn rate + <fault>     the burn rate scale and the fault's size fitted
                          together, for each fault in faults.FAULTS, and
                          for an inhibitor failure on each segment that was
                          designed with inhibited ends

A fault is reported as supported only if it lowers the misfit clearly below
burn rate only (by SUPPORT_GAIN), and hypotheses that fit about as well as
the best one (within TIE_RATIO) are listed as not distinguishable with this
data, instead of being ranked as if they were.

Misfit: the measured curve is shifted so its burn starts (5% of peak) line
up with the simulation's, both are put on one time grid over the union of
the two burns, and the RMS difference is taken, as a fraction of the
measurement's average over its burn, for thrust and (if given) pressure;
the misfit is their mean.

    from diagnostic_agent.diagnose import diagnose
    result = diagnose(design_params, {'time': t, 'thrust': f, 'pressure': p})
    print('\\n'.join(result['text']))

CLI:
    python diagnostic_agent/diagnose.py --params-json design.json \\
        --measured-csv firing.csv [--out-dir out/diag]
(the CSV has time and thrust columns, and pressure if logged; Pa.)
Writes report.md (diagnosis, then causes, checks and fixes from the
failure-mode knowledge base, diagnostic_agent/advise.py), diagnosis.json and
diagnosis.png.
"""
import argparse
import csv
import json
import math
import multiprocessing
import os
import sys
import warnings

import numpy as np
from scipy.optimize import minimize, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from design_agent.curve_matching import burn_window
from diagnostic_agent.faults import FAULTS, inhibited_segments, simulate_faulted

warnings.filterwarnings('ignore', category=RuntimeWarning)

SUPPORT_GAIN = 0.25   # a fault must cut the burn-rate-only misfit by this share
TIE_RATIO = 1.15      # within this factor of the best misfit: not distinguishable
FIT_EVALS_1D = 14
FIT_EVALS_2D = 45
FAIL = 10.0
FIT_FAULTS = [k for k in FAULTS if k not in ('burn_rate', 'inhibitor_failure')]


def ignition_time(t, y, threshold: float = 0.05) -> float:
    """When y first crosses threshold x its peak, interpolated between
    samples, so a coarse simulation and a finely sampled measurement of the
    same curve line up exactly."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    level = threshold * y.max()
    i = int(np.argmax(y >= level))
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1]))


def misfit(sim: dict, meas: dict, dt: float = None) -> dict:
    """{'total', 'thrust', 'pressure'} relative RMS differences (pressure
    None if not measured). See the module docstring."""
    st, sf = np.asarray(sim['time'], float), np.asarray(sim['thrust'], float)
    mt, mf = np.asarray(meas['time'], float), np.asarray(meas['thrust'], float)
    s0, s1 = burn_window(st, sf)
    m0, m1 = burn_window(mt, mf)
    shift = ignition_time(st, sf) - ignition_time(mt, mf)
    mt = mt + shift
    dt = dt or max((max(s1, m1 + shift) - s0) / 400, 1e-4)
    grid = np.arange(min(s0, m0 + shift), max(s1, m1 + shift) + dt, dt)

    def rel(sy, my):
        a = np.interp(grid, st, sy, left=0, right=0)
        b = np.interp(grid, mt, my, left=0, right=0)
        burn = (grid >= m0 + shift) & (grid <= m1 + shift)
        scale = max(np.mean(b[burn]) if burn.any() else np.mean(b), 1e-9)
        return float(np.sqrt(np.mean((a - b) ** 2)) / scale)
    out = {'thrust': rel(sf, mf), 'pressure': None, 'shift': float(shift)}
    if meas.get('pressure') is not None:
        out['pressure'] = rel(np.asarray(sim['pressure'], float),
                              np.asarray(meas['pressure'], float))
        out['total'] = (out['thrust'] + out['pressure']) / 2
    else:
        out['total'] = out['thrust']
    return out


def _bounds(name):
    return FAULTS[name][0]


def _fit_job(job):
    """job = (hypothesis name, params, measured, fixed faults, free fault
    names). Fits the free faults (burn rate first) by bounded search on the
    simulator. Top level so it pickles to worker processes."""
    name, params, meas, fixed, free = job
    best = {'misfit': None, 'faults': None}

    def run(values):
        faults = dict(fixed, **dict(zip(free, values)))
        try:
            sim = simulate_faulted(params, faults)
            m = misfit(sim, meas)
        except Exception:
            return FAIL
        if best['misfit'] is None or m['total'] < best['misfit']['total']:
            best.update(misfit=m, faults=faults, time=sim['time'].tolist(),
                        thrust=sim['thrust'].tolist(), pressure=sim['pressure'].tolist())
        return m['total']

    lo = np.array([_bounds(f)[0] for f in free], float)
    hi = np.array([_bounds(f)[1] for f in free], float)
    if not free:
        run([])
    elif len(free) == 1:
        minimize_scalar(lambda u: run([lo[0] + u * (hi[0] - lo[0])]), bounds=(0, 1),
                        method='bounded', options={'maxiter': FIT_EVALS_1D, 'xatol': 1e-3})
    else:
        nominal = np.array([FAULTS[f][1] for f in free], float)
        u0 = np.clip((nominal - lo) / (hi - lo), 0.02, 0.98)
        minimize(lambda u: run(lo + np.clip(u, 0, 1) * (hi - lo)), u0, method='Nelder-Mead',
                 options={'maxfev': FIT_EVALS_2D, 'xatol': 1e-3, 'fatol': 1e-4,
                          'initial_simplex': [u0, u0 + [0.08, 0], u0 + [0, 0.15]]})
    best['name'] = name
    return best


def describe_faults(faults: dict) -> str:
    bits = []
    for k, v in faults.items():
        if k == 'burn_rate':
            bits.append(f"burn rate x{v:.3f}")
        elif k == 'throat_erosion':
            bits.append(f"throat erosion {v:.2e} m/s/Pa")
        elif k == 'throat_scale':
            bits.append(f"throat diameter x{v:.3f}")
        elif k == 'nozzle_efficiency':
            bits.append(f"nozzle efficiency x{v:.3f}")
        elif k == 'core_scale':
            bits.append(f"core diameter x{v:.3f}")
        elif k == 'erosive':
            bits.append(f"erosive burning k={v:.2f}")
        elif k == 'inhibitor_failure':
            bits.append(f"inhibitor failed on segment {int(v) + 1}")
    return ', '.join(bits) or 'as designed'


def diagnose(params: dict, measured: dict, pool=None) -> dict:
    """Ranks fault hypotheses for a measured curve. measured = {'time',
    'thrust', optional 'pressure'}; arrays in s, N, Pa."""
    meas = {k: (None if v is None else np.asarray(v, float)) for k, v in measured.items()}
    nominal = _fit_job(('nominal', params, meas, {}, []))
    br = _fit_job(('burn rate only', params, meas, {}, ['burn_rate']))
    # Each fault's search starts from the design's own burn rate, not from
    # the burn-rate-only fit: that fit has already bent the burn rate to
    # make up for whatever the fault does, a worse place to start from.
    jobs = [(f"burn rate + {FAULTS[f][2]}", params, meas, {}, ['burn_rate', f])
            for f in FIT_FAULTS]
    jobs += [(f"burn rate + inhibitor failure, segment {j + 1}", params, meas,
              {'inhibitor_failure': j}, ['burn_rate']) for j in inhibited_segments(params)]
    fitted = pool.map(_fit_job, jobs, chunksize=1) if pool else list(map(_fit_job, jobs))
    hyps = [h for h in [nominal, br] + fitted if h['misfit'] is not None]
    for h in hyps:
        h['fault'] = next((k for k in h['faults'] if k != 'burn_rate'), None)
    base = br['misfit']['total'] if br['misfit'] else nominal['misfit']['total']
    for h in hyps:
        h['gain_vs_burn_rate'] = 1 - h['misfit']['total'] / base if base > 0 else 0.0
        h['supported'] = bool(h['fault'] and h['gain_vs_burn_rate'] >= SUPPORT_GAIN)
    ranked = sorted(hyps, key=lambda h: h['misfit']['total'])
    best = ranked[0]
    ties = [h for h in ranked[1:] if h['misfit']['total'] <= best['misfit']['total'] * TIE_RATIO]
    out = {'ranked': ranked, 'best': best['name'], 'ties': [h['name'] for h in ties],
           'baseline': base, 'nominal': nominal['misfit']['total'] if nominal['misfit'] else None,
           'has_pressure': meas.get('pressure') is not None}
    out['verdict'] = _verdict(ranked, ties)
    out['text'] = _text(out)
    return out


def _verdict(ranked, ties) -> str:
    best = ranked[0]
    if not best['supported']:
        return 'burn rate offset only'
    if any(t['fault'] and t['fault'] != best['fault'] for t in ties):
        return 'ambiguous'
    return best['fault']


def _text(r) -> list:
    rk = r['ranked']
    nom = next(h for h in rk if h['name'] == 'nominal')
    br = next((h for h in rk if h['name'] == 'burn rate only'), None)
    lines = [f"Measured vs designed: misfit {nom['misfit']['total']:.1%} of the measured average "
             f"({'thrust and pressure' if r['has_pressure'] else 'thrust only'})."]
    if br:
        lines.append(f"A burn rate offset alone ({describe_faults(br['faults'])}) brings it to "
                     f"{br['misfit']['total']:.1%}; every fault below is fitted together with "
                     f"its own burn rate scale and has to do clearly better than that "
                     f"(a {SUPPORT_GAIN:.0%} lower misfit) to count as supported.")
    best = rk[0]
    if r['verdict'] == 'burn rate offset only':
        lines.append("No fault does clearly better than a burn rate offset: the firing is "
                     "consistent with the design plus a propellant batch that burns "
                     f"{'faster' if br and br['faults']['burn_rate'] > 1 else 'slower'} than "
                     f"the model.")
    else:
        lines.append(f"Best explanation: {best['name']} ({describe_faults(best['faults'])}), "
                     f"misfit {best['misfit']['total']:.1%}, {best['gain_vs_burn_rate']:.0%} below "
                     f"burn rate only.")
        if r['verdict'] == 'ambiguous':
            others = [h for h in rk[1:] if h['name'] in r['ties'] and h['fault']]
            lines.append("Not distinguishable from it with this data (within "
                         f"{TIE_RATIO - 1:.0%}): " + '; '.join(
                             f"{h['name']} ({describe_faults(h['faults'])}, "
                             f"{h['misfit']['total']:.1%})" for h in others)
                         + ('. A pressure trace would help separate them.'
                            if not r['has_pressure'] else '.'))
    lines.append('All hypotheses: ' + '; '.join(
        f"{h['name']} {h['misfit']['total']:.1%}" for h in rk) + '.')
    return lines


def read_measured(path: str) -> dict:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {'time': np.array([float(r['time']) for r in rows]),
           'thrust': np.array([float(r['thrust']) for r in rows]), 'pressure': None}
    if rows and 'pressure' in rows[0] and rows[0]['pressure'] not in ('', None):
        out['pressure'] = np.array([float(r['pressure']) for r in rows])
    return out


def plot(result: dict, measured: dict, path: str, top: int = 3):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    has_p = measured.get('pressure') is not None
    fig, axes = plt.subplots(1, 2 if has_p else 1, figsize=(13 if has_p else 7, 4.4),
                             squeeze=False)
    shown = [h for h in result['ranked'] if h['name'] == 'nominal'] + \
        [h for h in result['ranked'] if h['name'] != 'nominal'][:top]
    for k, key in enumerate(['thrust'] + (['pressure'] if has_p else [])):
        ax = axes[0][k]
        sh = shown[0]['misfit']['shift']
        ax.plot(np.asarray(measured['time']) + sh, measured[key], 'k.', ms=2, label='measured')
        for h in shown:
            ax.plot(h['time'], h[key], lw=1.4, ls='--' if h['name'] == 'nominal' else '-',
                    label=f"{h['name']} ({h['misfit']['total']:.1%})")
        ax.set_xlabel('time (s)')
        ax.set_ylabel('thrust (N)' if key == 'thrust' else 'pressure (Pa)')
        ax.grid(alpha=.3)
        if k == 0:
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_curves(result: dict, measured: dict, out_dir: str, max_points: int = 500):
    """curves.json for the interface: the measurement and each hypothesis's
    simulated thrust and pressure, on the measurement's time base (each
    hypothesis has its own ignition shift, as misfit() aligns them)."""
    def thin(a):
        a = np.asarray(a, float)
        idx = np.unique(np.linspace(0, len(a) - 1, min(len(a), max_points)).astype(int))
        return a[idx].tolist()
    out = {'measured': {k: (None if measured.get(k) is None else thin(measured[k]))
                        for k in ('time', 'thrust', 'pressure')},
           'hypotheses': []}
    for h in result['ranked']:
        if not h.get('time'):
            continue
        shift = h['misfit']['shift']
        out['hypotheses'].append({
            'name': h['name'], 'time': thin(np.asarray(h['time'], float) - shift),
            'thrust': thin(h['thrust']),
            'pressure': thin(h['pressure']) if h.get('pressure') else None})
    with open(os.path.join(out_dir, 'curves.json'), 'w') as f:
        json.dump(out, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--params-json', required=True, help='design as JSON text or a file path')
    ap.add_argument('--measured-csv', required=True, help='time, thrust[, pressure] columns')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--out-dir', default='outputs/diagnose')
    args = ap.parse_args()
    text = args.params_json
    params = json.load(open(text)) if os.path.exists(text) else json.loads(text)
    meas = read_measured(args.measured_csv)
    pool = multiprocessing.Pool(args.workers) if args.workers > 1 else None
    try:
        r = diagnose(params, meas, pool)
    finally:
        if pool:
            pool.close()
            pool.join()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'diagnosis.json'), 'w') as f:
        json.dump({k: v for k, v in r.items() if k != 'ranked'} | {'ranked': [
            {k: v for k, v in h.items() if k not in ('time', 'thrust', 'pressure')}
            for h in r['ranked']]}, f, indent=1, default=float)
    plot(r, meas, os.path.join(args.out_dir, 'diagnosis.png'))
    save_curves(r, meas, args.out_dir)
    from diagnostic_agent.advise import advice_md, advise
    adv = advise(r, meas)
    with open(os.path.join(args.out_dir, 'advice.json'), 'w') as f:
        json.dump(adv, f, indent=1, default=float)
    report = ('# Diagnosis\n\n' + '\n'.join(f"- {l}" for l in r['text'])
              + '\n\n![diagnosis](diagnosis.png)\n\n## What could cause it, what to check, '
                'how to fix it\n\n' + advice_md(adv))
    with open(os.path.join(args.out_dir, 'report.md'), 'w') as f:
        f.write(report)
    print(report)


if __name__ == '__main__':
    main()
