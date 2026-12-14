"""
Which propellant a sweep CSV or a trained surrogate was simulated with, so
data made before a propellant change is detected instead of silently mixed
with the current simulator.

A sweep records it in a sidecar next to its CSV (<stem>_meta.json, written
by scripts/generate_sweep_data_lhs.py); a surrogate stores it under the
'propellant' key of its joblib dict (copied from its training sweep). Sweeps
and surrogates from before this file existed have neither, and were all made
with KNSU, so that is what a missing record means.
"""
import json
import os
import warnings


LEGACY_PROPELLANT = 'KNSU'


def current_propellant() -> str:
    """The simulator's propellant now (simulator_bridge/propellants.py),
    with any optional physics on (simulator_bridge/physics.py), so data
    simulated without them counts as stale."""
    from simulator_bridge import physics
    from simulator_bridge.propellants import active_name
    return active_name() + physics.label()


def meta_path(csv_path: str) -> str:
    return os.path.splitext(csv_path)[0] + '_meta.json'


def write_sweep_meta(csv_path: str, **extra) -> None:
    with open(meta_path(csv_path), 'w') as f:
        json.dump({'propellant': current_propellant(), **extra}, f, indent=2)


def read_sweep_meta(csv_path: str) -> dict:
    try:
        with open(meta_path(csv_path)) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def sweep_propellant(csv_path: str) -> str:
    return read_sweep_meta(csv_path).get('propellant', LEGACY_PROPELLANT)


_warned = set()


def warn_if_stale(model: dict, name: str) -> bool:
    """Warns once per surrogate if it was trained on another propellant than
    the simulator now uses. Returns True if stale."""
    trained = model.get('propellant', LEGACY_PROPELLANT)
    if trained == current_propellant():
        return False
    if name not in _warned:
        _warned.add(name)
        warnings.warn(f"{name} surrogate was trained on {trained} but the simulator uses "
                      f"{current_propellant()}; its predictions are off until it is retrained "
                      f"(fallback simulations and real re-simulations are not affected).",
                      stacklevel=3)
    return True
