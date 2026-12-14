"""
Trains the whole-curve surrogates (surrogate/curve_surrogate.py), one per
grain type, on the active propellant's LHS library: the training sweep
trains, the holdout sweep scores. Writes
surrogate/curve_models/<propellant>/<grain>.joblib.

Usage (openMotor on PYTHONPATH):
    python surrogate/train_curve_surrogate.py [--propellant KNSB] [--grains BATES Star]
"""
import argparse
import os
import sys
import time
import warnings

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from design_agent import match_curve  # noqa: E402
from simulator_bridge.propellants import add_propellant_arg, apply_propellant_arg  # noqa: E402
from surrogate.curve_surrogate import curve_features, predict_curves  # noqa: E402

GRAINS = ['BATES', 'Finocyl', 'Hybrid', 'Star']
N_PCA = 16
N_NETS = 4


def model_path(propellant: str, grain: str) -> str:
    return os.path.join(ROOT, 'surrogate', 'curve_models', propellant, f'{grain}.joblib')


def dataset(entries, encode):
    X, Y = [], []
    for e in entries:
        if len(e['time']) < 4 or max(e['thrust']) <= 0:
            continue
        d = e['params']['diameter']
        ltb, lmean, shape = curve_features(e['time'], e['thrust'], d)
        X.append(encode(e['params'])[1:])
        Y.append(np.concatenate([[ltb, lmean, np.log(max(e['peak_pressure'], 1.0))], shape]))
    return np.array(X), np.array(Y)


def train(grain: str, propellant: str, seed: int = 0) -> dict:
    entries = match_curve._load_library(grain, propellant)
    encode = match_curve.ENCODERS[grain]
    train_e = [e for e in entries if not e['source'].startswith('lhs_holdout')]
    hold_e = [e for e in entries if e['source'].startswith('lhs_holdout')]
    X, Y = dataset(train_e, encode)
    Xh, Yh = dataset(hold_e, encode)
    pca = PCA(n_components=N_PCA, random_state=seed).fit(Y[:, 3:])
    T = np.hstack([Y[:, :3], pca.transform(Y[:, 3:])])
    x_scaler, y_scaler = StandardScaler().fit(X), StandardScaler().fit(T)
    t0 = time.time()
    nets = []
    for k in range(N_NETS):  # an ensemble: their disagreement flags shaky predictions
        net = MLPRegressor(hidden_layer_sizes=(128, 128, 64), activation='relu', alpha=1e-4,
                           learning_rate_init=2e-3, max_iter=600, early_stopping=True,
                           validation_fraction=0.1, n_iter_no_change=30,
                           random_state=seed + k)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            net.fit(x_scaler.transform(X), y_scaler.transform(T))
        nets.append(net)
    model = {'grain': grain, 'propellant': propellant, 'nets': nets, 'pca': pca,
             'x_scaler': x_scaler, 'y_scaler': y_scaler, 'n_train': len(X),
             'x_bounds': np.array([X.min(axis=0), X.max(axis=0)])}

    p = predict_curves(model, Xh)
    shape_err = np.sqrt(np.mean((p['shape'] - Yh[:, 3:]) ** 2, axis=1))
    tb_err = np.abs(p['burn_time'] / np.exp(Yh[:, 0]) - 1)
    mean_err = np.abs(p['mean_thrust'] / np.exp(Yh[:, 1]) - 1)
    pp_err = np.abs(p['peak_pressure'] / np.exp(Yh[:, 2]) - 1)
    model['holdout'] = {'n': len(Xh), 'shape_rms': float(np.median(shape_err)),
                        'shape_rms_p90': float(np.percentile(shape_err, 90)),
                        'burn_time_err': float(np.median(tb_err)),
                        'mean_thrust_err': float(np.median(mean_err)),
                        'peak_pressure_err': float(np.median(pp_err))}
    h = model['holdout']
    print(f"  {grain:<8} {len(X)} train / {len(Xh)} holdout, {time.time() - t0:.0f}s: "
          f"shape RMS {h['shape_rms']:.3f} (p90 {h['shape_rms_p90']:.3f}), burn time "
          f"{100 * h['burn_time_err']:.1f}%, mean thrust {100 * h['mean_thrust_err']:.1f}%, "
          f"peak pressure {100 * h['peak_pressure_err']:.1f}% (medians)", flush=True)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--grains', nargs='+', default=GRAINS, choices=GRAINS)
    add_propellant_arg(parser)
    args = parser.parse_args()
    propellant = apply_propellant_arg(args)
    print(f"Whole-curve surrogates for {propellant}")
    for grain in args.grains:
        model = train(grain, propellant)
        path = model_path(propellant, grain)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(model, path)


if __name__ == '__main__':
    main()
