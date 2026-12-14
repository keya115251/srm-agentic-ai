"""
Whole-curve surrogate: predicts a grain's full thrust curve from its shape,
so the curve matcher can search the whole design space instead of only
around saved library designs.

Size drops out exactly (simulator_bridge/scaling.py): a design scaled by s
burns s times longer with s^2 the thrust and the same pressure. So a curve
is stored size-free, as

    burn time / D,   mean thrust / D^2,   peak pressure,
    shape: thrust / mean thrust at 64 evenly spaced fractions of the burn,

and the model's inputs are the shape ratios alone (match_curve.py's
encoders without the diameter). The 64-point shape is compressed with PCA;
a small neural network (scikit-learn MLPRegressor) predicts the log burn
time, log mean thrust, log peak pressure and the PCA scores together.
One model per grain type and propellant, trained on that propellant's LHS
library (scripts/generate_sweep_data_lhs.py) by train_curve_surrogate.py.

predict_curves(model, X) returns curves for a batch of shape vectors at a
reference diameter of 1 m; scale them with curve_at_diameter().
"""
import numpy as np

N_SHAPE = 64
SHAPE_U = (np.arange(N_SHAPE) + 0.5) / N_SHAPE


def curve_features(time, thrust, diameter):
    """(log burn time/D, log mean thrust/D^2, shape[64]) of one curve."""
    t, f = np.asarray(time, float), np.asarray(thrust, float)
    tb = t[-1]
    mean = np.trapezoid(f, t) / tb
    shape = np.interp(SHAPE_U * tb, t, f) / mean
    return np.log(tb / diameter), np.log(mean / diameter ** 2), shape


def predict_curves(model: dict, X, member: int = None) -> dict:
    """Batch prediction for shape vectors X (n x d, the encoder output
    without the diameter), at diameter 1 m: the ensemble mean, or one
    member's. Returns arrays burn_time (n), mean_thrust (n), peak_pressure
    (n), shape (n x 64), impulse (n)."""
    X = np.atleast_2d(np.asarray(X, float))
    xs = model['x_scaler'].transform(X)
    nets = model['nets'] if member is None else [model['nets'][member]]
    y = np.mean([np.atleast_2d(n.predict(xs)) for n in nets], axis=0)
    y = model['y_scaler'].inverse_transform(y)
    shape = model['pca'].inverse_transform(y[:, 3:])
    shape = np.clip(shape, 0, None)
    shape /= shape.mean(axis=1, keepdims=True)
    tb, mean = np.exp(y[:, 0]), np.exp(y[:, 1])
    return {'burn_time': tb, 'mean_thrust': mean, 'peak_pressure': np.exp(y[:, 2]),
            'shape': shape, 'impulse': tb * mean}


def curve_at_diameter(pred: dict, i: int, diameter: float):
    """(time, thrust) of prediction i at a diameter, with zero end points."""
    tb = pred['burn_time'][i] * diameter
    f = pred['shape'][i] * pred['mean_thrust'][i] * diameter ** 2
    t = np.concatenate([[0.0], SHAPE_U * tb, [tb]])
    return t, np.concatenate([[0.0], f, [0.0]])
