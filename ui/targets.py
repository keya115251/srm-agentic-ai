"""
Target thrust curves for the interface: read from a CSV (time, thrust) or
built for a motor class when there is no curve to match.

A class target is a simple curve with the class's middle impulse
(motor_class.class_target, e.g. H -> 226 Ns), the chosen burn time and one
of a few textbook shapes. It only says "this much impulse, over this long,
roughly this shape"; a real datasheet or test-fire curve is always the
better target when there is one.
"""
import io
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator_bridge.motor_class import CLASSES, class_of, class_target  # noqa: E402

SHAPES = {
    'Neutral': lambda u: np.ones_like(u),
    'Progressive': lambda u: 0.75 + 0.5 * u,
    'Regressive': lambda u: 1.25 - 0.5 * u,
    'Boost then sustain': lambda u: np.where(u < 0.25, 1.8, 0.75),
}

# numpy 2.0 renamed trapz to trapezoid
_trapz = getattr(np, 'trapezoid', None) or np.trapz

RAMP_UP = 0.04   # fraction of burn time to reach full thrust
TAIL_OFF = 0.08  # fraction of burn time to fall back to zero


def read_curve(source) -> pd.DataFrame:
    """A path or an uploaded file with time and thrust columns (any case,
    extra columns ignored), sorted by time, starting at t >= 0."""
    if hasattr(source, 'getvalue'):
        source = io.BytesIO(source.getvalue())
    df = pd.read_csv(source)
    cols = {c.strip().lower(): c for c in df.columns}
    if 'time' not in cols or 'thrust' not in cols:
        raise ValueError(f"needs 'time' and 'thrust' columns, found {list(df.columns)}")
    df = df[[cols['time'], cols['thrust']]]
    df.columns = ['time', 'thrust']
    df = df.apply(pd.to_numeric, errors='coerce').dropna().sort_values('time')
    if len(df) < 3:
        raise ValueError('needs at least 3 rows of numbers')
    return df.reset_index(drop=True)


def class_curve(letter: str, burn_time: float, shape: str, n: int = 200) -> pd.DataFrame:
    """A curve of the class's middle impulse lasting burn_time seconds, ramps
    included, so its measured burn time (5% of peak) is about burn_time."""
    t_end = burn_time
    t = np.linspace(0.0, t_end, n)
    u = np.clip(t / burn_time, 0, 1)
    envelope = np.clip(t / (RAMP_UP * burn_time), 0, 1)
    envelope *= np.clip((t_end - t) / (TAIL_OFF * burn_time), 0, 1)
    f = SHAPES[shape](u) * envelope
    f *= class_target(letter) / _trapz(f, t)
    return pd.DataFrame({'time': t, 'thrust': f})


def summary(df: pd.DataFrame) -> dict:
    t, f = df['time'].to_numpy(), df['thrust'].to_numpy()
    impulse = float(_trapz(f, t))
    on = np.flatnonzero(f >= 0.05 * f.max())
    burn = float(t[on[-1]] - t[on[0]]) if len(on) else 0.0
    return {'impulse': impulse, 'burn_time': burn, 'peak': float(f.max()),
            'avg': impulse / burn if burn > 0 else math.nan, 'class': class_of(impulse)}


CLASS_LETTERS = list(CLASSES)
