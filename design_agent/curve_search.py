"""
Global curve search with the whole-curve surrogate
(surrogate/curve_surrogate.py): proposes designs anywhere in a grain type's
shape space, not only near saved library designs.

For one grain type and target curve:
  1. Draw --surrogate-samples Latin hypercube shapes, predict every curve
     in one batch, size each to the target impulse (exact, by scaling) and
     score it with the matcher's score (nRMSE + 0.5 |impulse error| + 0.5
     |burn time error|) on predicted curves.
  2. Polish the best few with Nelder-Mead on the surrogate.
  3. Return the best distinct shapes as full design parameters. The matcher
     simulates them for real and ranks them with the library designs, so a
     surrogate error can only cost a wasted simulation, never a wrong
     answer.

Predicted peak pressure above max_pressure (if set) rules a shape out.
"""
import functools
import os

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from surrogate.curve_surrogate import SHAPE_U, predict_curves

UNCERTAINTY_WEIGHT = 2.0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@functools.lru_cache(maxsize=None)
def load_model(propellant: str, grain: str):
    path = os.path.join(ROOT, 'surrogate', 'curve_models', propellant, f'{grain}.joblib')
    return joblib.load(path) if os.path.exists(path) else None


class _Target:
    def __init__(self, time, thrust, n=240):
        time, thrust = np.asarray(time, float), np.asarray(thrust, float)
        self.impulse = np.trapezoid(thrust, time)
        above = np.flatnonzero(thrust >= 0.05 * thrust.max())
        self.burn_time = time[above[-1]] - time[above[0]]
        self.avg = self.impulse / self.burn_time
        self.time, self.thrust, self.n = time, thrust, n


def _scores(pred, target: _Target, window):
    """Matcher score of every predicted curve once sized to the target
    impulse; also returns each one's diameter."""
    d = np.clip(np.cbrt(target.impulse / pred['impulse']), *window)
    tb = pred['burn_time'] * d
    mean = pred['mean_thrust'] * d * d
    t_end = np.maximum(tb, target.time[-1])
    out = np.empty(len(d))
    for i in range(len(d)):
        g = np.linspace(0, t_end[i], target.n)
        c = np.interp(g, np.concatenate([[0], SHAPE_U * tb[i], [tb[i]]]),
                      np.concatenate([[0], pred['shape'][i] * mean[i], [0]]), right=0)
        y = np.interp(g, target.time, target.thrust, right=0)
        burning = (c > 0.05 * c.max()) | (y > 0.05 * target.thrust.max())
        nrmse = np.sqrt(np.mean((c[burning] - y[burning]) ** 2)) / target.avg
        # burn time as the matcher measures it: above 5% of peak thrust
        above = np.flatnonzero(c >= 0.05 * c.max())
        tb_c = g[above[-1]] - g[above[0]] if above.size else 0.0
        out[i] = (nrmse + 0.5 * abs(mean[i] * tb[i] / target.impulse - 1)
                  + 0.5 * abs(tb_c / target.burn_time - 1))
    return out, d


def propose(space, target_time, target_thrust, propellant, n_samples=20000, n_out=4,
            max_pressure=None, seed=0):
    """Up to n_out design parameter dicts for space (a GrainSpace), best
    predicted first, or [] if this grain type has no curve model."""
    model = load_model(propellant, space.name)
    if model is None:
        return []
    target = _Target(target_time, target_thrust)
    bounds = np.array(space.bounds)
    lo, hi = bounds[1:, 0], bounds[1:, 1]
    window = tuple(bounds[0])
    # stay inside what the model was trained on
    lo, hi = np.maximum(lo, model['x_bounds'][0]), np.minimum(hi, model['x_bounds'][1])

    def objective(X):
        # Scored per ensemble member: a shape only the mean likes, with the
        # members disagreeing, is one the model is unsure of, and the
        # optimizer would otherwise seek those out.
        each = []
        for k in range(len(model['nets'])):
            pred = predict_curves(model, X, member=k)
            s_k, d = _scores(pred, target, window)
            if max_pressure:
                s_k = np.where(pred['peak_pressure'] > max_pressure, s_k + 10, s_k)
            each.append(s_k)
        each = np.nan_to_num(np.array(each), nan=10.0)
        _, d = _scores(predict_curves(model, X), target, window)
        return each.mean(axis=0) + UNCERTAINTY_WEIGHT * each.std(axis=0), d

    X = lo + qmc.LatinHypercube(d=len(lo), seed=seed).random(n_samples) * (hi - lo)
    s, _ = objective(X)
    starts = X[np.argsort(s)[:3 * n_out]]

    polished = []
    for x0 in starts:
        r = minimize(lambda x: objective(np.clip(x, lo, hi)[None])[0][0], x0,
                     method='Nelder-Mead',
                     options={'maxfev': 300, 'xatol': 1e-4, 'fatol': 1e-5})
        polished.append(np.clip(r.x, lo, hi))
    P = np.array(polished)
    s, d = objective(P)
    out, seen = [], []
    for i in np.argsort(s):
        key = np.round((P[i] - lo) / (hi - lo), 2)
        if any(np.array_equal(key, k) for k in seen):
            continue
        seen.append(key)
        out.append({'params': space.decode(np.concatenate([[d[i]], P[i]])),
                    'predicted_score': float(s[i])})
        if len(out) == n_out:
            break
    return out
