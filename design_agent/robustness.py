"""
Error bands: how much a design's curve moves when the motor that gets built
differs a little from the one designed. Each run draws

  burn rate   x N(1, burn_rate_sd), the same for the whole motor (batch to
              batch propellant variation; simulator_bridge/physics.py
              scales a in every tab)
  sizes       every length, diameter and fin/point size + N(0, size_sd)
  throat      + N(0, throat_sd) (and the exit with it)

and simulates the result. The defaults (3% burn rate, 0.1 mm sizes, 0.05 mm
throat, all one standard deviation) are placeholders for a hobby casting
and machining setup; put in the team's measured spread when known.

summarize() gives 5th / 50th / 95th percentiles of the curve on a common
time grid and of the headline numbers, and the share of runs that break a
limit (pressure, alerts, case structure).
"""
import os
import warnings
from dataclasses import dataclass

import numpy as np

from simulator_bridge.physics import BURN_RATE_SCALE_ENV

INT_KEYS = {'numFins', 'numPoints', 'inhibitedEnds'}
THROAT_KEYS = {'throat', 'exit'}


@dataclass(frozen=True)
class Tolerances:
    burn_rate_sd: float = 0.03
    size_sd: float = 0.1e-3
    throat_sd: float = 0.05e-3


def perturb(params: dict, rng, tol: Tolerances) -> dict:
    def one(k, v):
        if k in INT_KEYS or not isinstance(v, float):
            return v
        sd = tol.throat_sd if k in THROAT_KEYS else tol.size_sd
        return max(v + rng.normal(0, sd), 0.2 * v)

    out = {k: one(k, v) for k, v in params.items() if k != 'segments'}
    if 'segments' in params:
        out['segments'] = [{k: one(k, v) for k, v in s.items()} for s in params['segments']]
    if 'exit' in out and 'throat' in out:  # keep the nozzle a nozzle
        out['exit'] = max(out['exit'], out['throat'] * 1.05)
    return out


def _run(job):
    space, params, scale = job
    os.environ[BURN_RATE_SCALE_ENV] = repr(scale)
    warnings.filterwarnings('ignore')
    try:
        sim = space.simulate(params)
    except Exception:
        return None
    finally:
        os.environ.pop(BURN_RATE_SCALE_ENV, None)
    return {'params': params, 'burn_rate_scale': scale, 'peak_pressure': sim['peak_pressure'],
            'alerts': sim['alerts'], 'time': sim['time'], 'thrust': sim['thrust']}


def monte_carlo(space, params, n=200, pool=None, tol=Tolerances(), seed=0) -> list:
    rng = np.random.default_rng(seed)
    jobs = [(space, perturb(params, rng, tol), float(rng.normal(1, tol.burn_rate_sd)))
            for _ in range(n)]
    runs = pool.map(_run, jobs, chunksize=4) if pool else list(map(_run, jobs))
    return [r for r in runs if r is not None]


def summarize(runs, is_bad=None, n_grid=200) -> dict:
    """Percentile bands of thrust over time and of impulse, burn time, peak
    thrust and peak pressure. is_bad(run) -> bool marks runs that break a
    limit."""
    t_end = max(r['time'][-1] for r in runs)
    grid = np.linspace(0, t_end, n_grid)
    curves = np.array([np.interp(grid, r['time'], r['thrust'], right=0) for r in runs])
    stats = {
        'impulse': [np.trapezoid(r['thrust'], r['time']) for r in runs],
        'burn_time': [r['time'][-1] for r in runs],
        'peak_thrust': [max(r['thrust']) for r in runs],
        'peak_pressure': [r['peak_pressure'] for r in runs],
    }
    out = {'n': len(runs), 'time': grid,
           'thrust_p5': np.percentile(curves, 5, axis=0),
           'thrust_p50': np.percentile(curves, 50, axis=0),
           'thrust_p95': np.percentile(curves, 95, axis=0)}
    for k, v in stats.items():
        out[k] = dict(zip(('p5', 'p50', 'p95'), np.percentile(v, [5, 50, 95])))
    out['bad_fraction'] = float(np.mean([is_bad(r) for r in runs])) if is_bad else 0.0
    return out


def describe(s: dict) -> str:
    def rng(k, scale=1.0, fmt='.0f', unit=''):
        v = s[k]
        return (f"{v['p50'] * scale:{fmt}}{unit} (90% within {v['p5'] * scale:{fmt}}-"
                f"{v['p95'] * scale:{fmt}}{unit})")
    return (f"{s['n']} runs: impulse {rng('impulse', unit=' Ns')}, burn time "
            f"{rng('burn_time', fmt='.2f', unit=' s')}, peak thrust {rng('peak_thrust', unit=' N')}, "
            f"peak pressure {rng('peak_pressure', 1e-6, '.2f', ' MPa')}; "
            f"{100 * s['bad_fraction']:.0f}% break a limit")


def add_robustness_args(parser):
    g = parser.add_argument_group('error bands (design_agent/robustness.py)')
    g.add_argument('--mc-runs', type=int, default=200,
                   help='simulations of the best design with random build and propellant '
                        'variation (0 = off)')
    g.add_argument('--burn-rate-sd', type=float, default=Tolerances.burn_rate_sd,
                   help='propellant burn rate spread, fraction (1 standard deviation)')
    g.add_argument('--size-sd-mm', type=float, default=Tolerances.size_sd * 1e3,
                   help='grain size spread, mm (1 standard deviation)')
    g.add_argument('--throat-sd-mm', type=float, default=Tolerances.throat_sd * 1e3)


def tolerances_from_args(args) -> Tolerances:
    return Tolerances(args.burn_rate_sd, args.size_sd_mm / 1e3, args.throat_sd_mm / 1e3)
