"""
Dummy inputs and outputs for the demo interface (ui/demo.py).

Nothing here runs the simulator or reads the sweep libraries. Each "design"
is the target curve bent and stretched by a fixed amount, so the numbers are
made up, but every score is computed with the real scoring function
(design_agent/curve_matching.thrust_match), so the table and the curves
always agree with each other.
"""
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from design_agent.curve_matching import thrust_match  # noqa: E402

# name, segment types, (tilt, bulge, stretch, level, ripple) applied to the target
DESIGNS = [
    ('Finocyl',       ['Finocyl'],         (0.06, 0.03, 0.004, 1.00, 0.010)),
    ('Finocyl-BATES', ['Finocyl', 'BATES'], (-0.05, 0.05, 0.010, 1.01, 0.015)),
    ('BATES',         ['BATES'],           (0.22, 0.06, -0.045, 1.02, 0.008)),
    ('Star-BATES',    ['Star', 'BATES'],   (-0.18, 0.04, 0.030, 0.99, 0.020)),
    ('Star',          ['Star'],            (-0.30, 0.02, 0.060, 0.97, 0.012)),
    ('Hybrid',        ['Finocyl', 'BATES'], (0.12, -0.08, -0.020, 1.03, 0.010)),
]

GRAIN_SHAPE = {  # cross-section numbers for the drawings, as fractions of the radius
    'BATES':   {'core': 0.38},
    'Finocyl': {'core': 0.30, 'fins': 6, 'fin_len': 0.30, 'fin_w': 0.07},
    'Star':    {'points': 6, 'inner': 0.25, 'outer': 0.62},
}

LOG_LINES = [
    'propellant            KNSB   rho = 1841 kg/m^3   r = a P^n',
    'target                I = {I:.0f} Ns   t_b = {tb:.2f} s   class {cls}',
    'diameter window       18 - 250 mm   designs scaled to the target impulse',
    'screen  BATES         5000 library curves   4911 eligible',
    'screen  Finocyl       5000 library curves   4706 eligible',
    'screen  Hybrid        5000 library curves   4532 eligible',
    'screen  Star          5000 library curves   4689 eligible',
    'sample  Finocyl-BATES   48 Latin hypercube designs simulated',
    'sample  Star-BATES      48 Latin hypercube designs simulated',
    'refine  Nelder-Mead on the real simulator   40 evaluations per start',
    'structural checks     hoop, bulkhead, bolt shear   all margins > 0',
    'done',
]


def demo_target() -> pd.DataFrame:
    """A made-up K-class curve: quick rise, slight progressive plateau, tail-off."""
    t = np.linspace(0, 2.05, 300)
    rise = 1 - np.exp(-t / 0.03)
    plateau = 900 + 160 * (t / 1.8) - 60 * (t / 1.8) ** 2
    tail = np.clip((2.05 - t) / 0.3, 0, 1) ** 1.6
    f = rise * plateau * tail
    f[0] = 0.0
    return pd.DataFrame({'time': t, 'thrust': f})


def _design_curve(target: pd.DataFrame, knobs, seed: int):
    tilt, bulge, stretch, level, ripple = knobs
    t0, f0 = target['time'].to_numpy(), target['thrust'].to_numpy()
    u = t0 / t0[-1]
    rng = np.random.default_rng(seed)
    shape = 1 + tilt * (u - 0.5) + bulge * np.sin(math.pi * u)
    shape += ripple * np.convolve(rng.standard_normal(len(u)), np.ones(15) / 15, 'same') * 2.5
    t = t0 * (1 + stretch)
    return t, np.clip(f0 * shape * level / (1 + stretch), 0, None)


def _pressure(t, f, peak_mpa):
    """Chamber pressure that follows thrust, peaking at peak_mpa."""
    p = f / f.max() * peak_mpa
    return p ** 1.08 * peak_mpa / (peak_mpa ** 1.08)


def run_demo(target: pd.DataFrame) -> list:
    """Dummy results, best first, scored with the real thrust_match()."""
    out = []
    for i, (name, segs, knobs) in enumerate(DESIGNS):
        t, f = _design_curve(target, knobs, seed=11 + i)
        m = thrust_match(t, f, target['time'], target['thrust'])
        rng = np.random.default_rng(100 + i)
        d = 0.070 + 0.025 * rng.random()
        peak = 4.2 + 2.4 * rng.random()
        seg_len = [round(d * (1.6 + 1.2 * rng.random()), 4) for _ in segs]
        out.append({
            'name': name, 'segments': segs, 'time': t, 'thrust': f,
            'pressure': _pressure(t, f, peak), 'kn': _pressure(t, f, peak) / peak * (180 + 90 * rng.random()),
            'match': m, 'peak_pressure_mpa': peak,
            'diameter_mm': d * 1000, 'throat_mm': d * 1000 * (0.24 + 0.08 * rng.random()),
            'segment_lengths_mm': [s * 1000 for s in seg_len],
            'margin': 0.25 + 0.9 * rng.random(),
        })
    return sorted(out, key=lambda r: r['match']['match_error'])
