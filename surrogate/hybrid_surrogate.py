"""
Range-guarded predictions from the BATES + Finocyl hybrid surrogate. Same
interface as surrogate/finocyl_surrogate.py.

The surrogate is a tree model, so outside the ranges it was trained on its
predictions flatten out instead of following the physics. predict() checks
each design against the training ranges (raw inputs and the derived physics
features such as initial Kn) before trusting the surrogate:

    from surrogate.hybrid_surrogate import predict
    out = predict(params)                  # flag only
    out = predict(params, fallback=True)   # run the real simulator if out of range

`out` holds the four targets plus:
    in_range      True if every checked value is inside the training range
    out_of_range  {name: (value, (min, max))} for each value outside it
    source        'surrogate' or 'simulator'
    scale         factor the design was scaled by to reach the training sizes
                  (see surrogate/guarded.py; any diameter F to N works)
    alerts        (fallback only) the simulator's alert messages
"""
import os
from functools import lru_cache

import joblib
import numpy as np

from simulator_bridge.provenance import warn_if_stale
from surrogate.guarded import guarded_predict
from surrogate.hybrid_features import PHYSICS_FEATURES, add_physics_features

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  'hybrid_surrogate_model.joblib')


@lru_cache(maxsize=4)
def load_model(path: str = DEFAULT_MODEL_PATH) -> dict:
    return joblib.load(path)


def check_range(params: dict, bounds: dict, features: list) -> dict:
    """Returns {name: (value, (min, max))} for every raw input or physics
    feature of `params` that falls outside the training range."""
    x = np.array([[params.get(f, 0) if f == 'inhibitedEnds' else params[f] for f in features]], dtype=float)
    values = add_physics_features(x)[0]
    out = {}
    for name, value in zip(features + PHYSICS_FEATURES, values):
        lo, hi = bounds[name]
        if not lo <= value <= hi:
            out[name] = (float(value), (lo, hi))
    return out


def predict(params: dict, fallback: bool = False,
            model_path: str = DEFAULT_MODEL_PATH) -> dict:
    d = load_model(model_path)
    warn_if_stale(d, 'Hybrid')
    return guarded_predict(d, params, fallback, check_range, _simulate)


def _simulate(params):
    # Imported here so surrogate-only callers don't need motorlib.
    from simulator_bridge.hybrid_motor import run_hybrid_sim
    return run_hybrid_sim(params)
