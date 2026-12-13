"""
Exact size scaling of a motor design and its simulated results.

Multiplying every length of a design (grain, core, fins, points, segment
lengths, throat, exit) by s gives a motor whose simulated curve is the
original one stretched s times in time and s^2 times in thrust: chamber
pressure, Kn and mass flux are unchanged, impulse is s^3 times. This holds
exactly in motorlib once the timestep and burnout threshold scale with the
motor (simulator_bridge/common.py motor_config_for), and is checked in
test/test_scaling.py.

So a design only needs simulating once, at any size: scale_params() and
scale_curve()/scale_summary() give the same motor at any other diameter.
The sweeps and surrogates are built at 60-100 mm and reach F to N this way.
"""
import math

# Exponent of s for each scalar output.
OUTPUT_EXPONENTS = {'total_impulse': 3, 'peak_thrust': 2, 'burn_time': 1,
                    'peak_pressure': 0, 'peak_kn': 0}


def scale_params(params: dict, s: float) -> dict:
    """Every float (a length, in m) times s; integers (fin and point counts)
    and strings kept. Works for single-grain params and for stacks."""
    out = {}
    for k, v in params.items():
        if k == 'segments':
            out[k] = [scale_params(seg, s) for seg in v]
        elif isinstance(v, float):
            out[k] = v * s
        else:
            out[k] = v
    return out


def scale_outputs(values: dict, s: float) -> dict:
    """Scalars from OUTPUT_EXPONENTS scaled; anything else is left as is."""
    return {k: v * s ** OUTPUT_EXPONENTS[k] if k in OUTPUT_EXPONENTS else v
            for k, v in values.items()}


def scale_curve(time, thrust, s: float):
    return [t * s for t in time], [f * s * s for f in thrust]


def scale_summary(summary: dict, s: float) -> dict:
    """A run_*_sim() result for the design scaled by s, without simulating."""
    out = scale_outputs(summary, s)
    if 'time' in summary:
        out['time'] = [t * s for t in summary['time']]
    if 'thrust' in summary:
        out['thrust'] = [f * s * s for f in summary['thrust']]
    return out


def scale_for_impulse(impulse: float, target_impulse: float) -> float:
    """The s that takes a design of `impulse` to `target_impulse`."""
    return (target_impulse / impulse) ** (1 / 3) if impulse > 0 else math.nan


def clip_scale(s: float, diameter: float, window) -> float:
    """s limited so the scaled diameter stays inside window = (min, max) m."""
    lo, hi = window
    return min(max(s, lo / diameter), hi / diameter)
