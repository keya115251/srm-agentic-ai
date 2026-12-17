"""
Which design inputs drive each surrogate's predictions (SHAP), and whether
the simulator agrees.

The four grain surrogates (BATES, Finocyl, Hybrid, Star) are gradient
boosted trees over the raw design inputs plus physics features computed
from them (Kn, port/throat ratio, ...). This script reports, per grain type
and per output (impulse, peak thrust, peak pressure, peak Kn):

  1. SHAP over the raw inputs: mean |SHAP value| of each input, as a share
     of the total, from a permutation explainer on the whole pipeline (so
     the physics features' effect is credited back to the inputs they are
     computed from).
  2. SHAP over the model's own features (raw + physics), from TreeExplainer
     on the boosted trees: which physics quantity the model leans on.
  3. A simulator cross-check. SHAP explains the surrogate, not the motor, so
     the same question is asked of openMotor: for a sample of designs, each
     input is swapped for its value in another valid design, both the
     simulator and the surrogate are run on the result, and the mean
     |change| of the output is the input's importance. The rank agreement
     (Spearman) between the simulator's and the surrogate's importances,
     and between the simulator's and SHAP's, says whether the surrogate's
     explanation can be trusted as a statement about the physics.

Designs are drawn uniformly inside each surrogate's training ranges (raw
inputs and physics features), i.e. the region the range guard accepts.

Usage:
    python surrogate/shap_explain.py --out-dir docs/explain/shap
    python surrogate/shap_explain.py --grains BATES Star --n-explain 200 --n-sim 30
Writes summary.md, shap.json and shap.png to --out-dir.
"""
import argparse
import importlib
import json
import multiprocessing
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

warnings.filterwarnings('ignore')

MODULES = {'BATES': 'surrogate.bates_surrogate', 'Finocyl': 'surrogate.finocyl_surrogate',
           'Hybrid': 'surrogate.hybrid_surrogate', 'Star': 'surrogate.star_surrogate'}
INTEGER_INPUTS = ('numFins', 'numPoints', 'inhibitedEnds')
TARGET_NAMES = {'total_impulse': 'impulse', 'peak_thrust': 'peak thrust',
                'peak_pressure': 'peak pressure', 'peak_kn': 'peak Kn'}


def load(grain: str):
    mod = importlib.import_module(MODULES[grain])
    return mod, mod.load_model()


def sample_designs(grain: str, n: int, seed: int = 0) -> np.ndarray:
    """n designs (rows of raw inputs, in the model's feature order) drawn
    uniformly inside the training ranges, keeping only those whose physics
    features are inside them too."""
    mod, d = load(grain)
    feats = d['features']
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(200):
        lo = np.array([d['bounds'][f][0] for f in feats], float)
        hi = np.array([d['bounds'][f][1] for f in feats], float)
        x = lo + rng.random((n * 4, len(feats))) * (hi - lo)
        for j, f in enumerate(feats):
            if f in INTEGER_INPUTS:
                x[:, j] = np.floor(lo[j] + rng.random(len(x)) * (hi[j] - lo[j] + 1))
                x[:, j] = np.clip(x[:, j], lo[j], hi[j])
        for row in x:
            if not mod.check_range(dict(zip(feats, row)), d['bounds'], feats):
                out.append(row)
                if len(out) == n:
                    return np.array(out)
    raise RuntimeError(f'{grain}: found only {len(out)} in-range designs')


def _params(feats, row):
    return {f: (int(v) if f in INTEGER_INPUTS else float(v)) for f, v in zip(feats, row)}


def shap_raw(grain: str, X: np.ndarray, background: np.ndarray) -> dict:
    """{target: {input: share of mean |SHAP|}} from a permutation explainer
    on the whole pipeline, over the raw inputs."""
    import shap
    _, d = load(grain)
    feats = d['features']
    out = {}
    for target in d['targets']:
        model = d['models'][target]
        ex = shap.PermutationExplainer(model.predict, shap.maskers.Independent(background),
                                       feature_names=feats, seed=0)
        sv = ex(X, silent=True).values
        imp = np.abs(sv).mean(axis=0)
        out[target] = dict(zip(feats, (imp / imp.sum()).tolist()))
    return out


def shap_features(grain: str, X: np.ndarray, top: int = 6) -> dict:
    """{target: [(feature, share), ...]} from TreeExplainer on the trees,
    over the model's own features (raw inputs + physics features)."""
    import shap
    _, d = load(grain)
    names = list(d['bounds'])
    out = {}
    for target in d['targets']:
        pipe = d['models'][target]
        Z = pipe[:-1].transform(X)
        sv = shap.TreeExplainer(pipe[-1]).shap_values(Z)
        imp = np.abs(sv).mean(axis=0)
        share = imp / imp.sum()
        order = np.argsort(-share)[:top]
        out[target] = [(names[i], float(share[i])) for i in order]
    return out


def _sim_job(job):
    grain, params = job
    mod, _ = load(grain)
    try:
        s = mod._simulate(params)
    except Exception:
        return None
    return {k: float(s[k]) for k in ('total_impulse', 'peak_thrust', 'peak_pressure', 'peak_kn')}


def swap_importance(grain: str, X: np.ndarray, donors: np.ndarray, pool=None) -> dict:
    """Simulator and surrogate importance of each raw input by the swap
    test: {'simulator': {target: {input: share}}, 'surrogate': {...},
    'n_pairs': {input: count}}. A pair counts only if both the base design
    and the swapped one simulate."""
    mod, d = load(grain)
    feats = d['features']
    rng = np.random.default_rng(1)
    base_jobs = [(grain, _params(feats, x)) for x in X]
    swaps = []
    for i, x in enumerate(X):
        for j in range(len(feats)):
            for _ in range(20):  # find a donor value that keeps the design in range
                y = x.copy()
                y[j] = donors[rng.integers(len(donors)), j]
                if y[j] != x[j] and not mod.check_range(dict(zip(feats, y)), d['bounds'], feats):
                    swaps.append((i, j, y))
                    break
    jobs = base_jobs + [(grain, _params(feats, y)) for _, _, y in swaps]
    res = pool.map(_sim_job, jobs, chunksize=4) if pool else list(map(_sim_job, jobs))
    base, swapped = res[:len(X)], res[len(X):]
    targets = d['targets']
    pred_base = {t: d['models'][t].predict(X) for t in targets}
    pred_swap = {t: d['models'][t].predict(np.array([y for _, _, y in swaps]))
                 if swaps else np.zeros(0) for t in targets}
    sim = {t: np.zeros(len(feats)) for t in targets}
    sur = {t: np.zeros(len(feats)) for t in targets}
    count = np.zeros(len(feats))
    for k, ((i, j, _), r) in enumerate(zip(swaps, swapped)):
        if r is None or base[i] is None:
            continue
        count[j] += 1
        for t in targets:
            sim[t][j] += abs(r[t] - base[i][t])
            sur[t][j] += abs(pred_swap[t][k] - pred_base[t][i])

    def shares(v):
        m = np.where(count > 0, v / np.maximum(count, 1), 0.0)
        return dict(zip(feats, (m / m.sum()).tolist())) if m.sum() > 0 else {}
    return {'simulator': {t: shares(sim[t]) for t in targets},
            'surrogate': {t: shares(sur[t]) for t in targets},
            'n_pairs': dict(zip(feats, count.astype(int).tolist()))}


def spearman(a: dict, b: dict) -> float:
    from scipy.stats import spearmanr
    keys = [k for k in a if k in b]
    if len(keys) < 3:
        return float('nan')
    return float(spearmanr([a[k] for k in keys], [b[k] for k in keys]).statistic)


def run(grains, n_background, n_explain, n_sim, workers, seed=0) -> dict:
    pool = multiprocessing.Pool(workers) if workers > 1 and n_sim > 0 else None
    out = {}
    try:
        for g in grains:
            X = sample_designs(g, n_background + n_explain, seed)
            bg, ex = X[:n_background], X[n_background:]
            r = {'n_explain': n_explain, 'n_background': n_background,
                 'shap_raw': shap_raw(g, ex, bg), 'shap_features': shap_features(g, ex)}
            if n_sim > 0:
                sw = swap_importance(g, ex[:n_sim], bg, pool)
                r['swap'] = sw
                r['agreement'] = {
                    t: {'surrogate_vs_simulator': spearman(sw['surrogate'][t], sw['simulator'][t]),
                        'shap_vs_simulator': spearman(r['shap_raw'][t], sw['simulator'][t])}
                    for t in r['shap_raw']}
            out[g] = r
            print(f"{g}: done", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    return out


def summary_md(res: dict) -> str:
    lines = ['# What drives the surrogates (SHAP), checked against the simulator', '',
             'Shares are mean |SHAP value| per input as a fraction of the total, over designs '
             'drawn uniformly inside each surrogate\'s training ranges. The simulator column '
             'is the swap test (surrogate/shap_explain.py): each input of a design is replaced '
             'by its value in another valid design and openMotor is re-run. rho is the '
             'Spearman rank agreement with the simulator; near 1 means the SHAP ranking is '
             'also the physics ranking, low or negative means it is a statement about the '
             'surrogate only.', '']
    for g, r in res.items():
        lines += [f"## {g}", '']
        for t, shares in r['shap_raw'].items():
            top = sorted(shares.items(), key=lambda kv: -kv[1])
            sim = r.get('swap', {}).get('simulator', {}).get(t, {})
            agr = r.get('agreement', {}).get(t, {})
            head = f"**{TARGET_NAMES.get(t, t).capitalize()}**"
            if agr:
                head += (f" (rho SHAP vs simulator {agr['shap_vs_simulator']:.2f}, "
                         f"surrogate vs simulator {agr['surrogate_vs_simulator']:.2f})")
            lines += [head, '', '| input | SHAP share | simulator share |', '|---|---|---|']
            for k, v in top:
                lines.append(f"| {k} | {v:.0%} | {sim[k]:.0%} |" if k in sim
                             else f"| {k} | {v:.0%} | n/a |")
            feats = ', '.join(f"{n} {s:.0%}" for n, s in r['shap_features'][t])
            lines += ['', f"Model features it leans on most: {feats}.", '']
    return '\n'.join(lines) + '\n'


def plot(res: dict, path: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    targets = ['total_impulse', 'peak_thrust', 'peak_pressure']
    fig, axes = plt.subplots(len(res), len(targets), figsize=(14, 3.2 * len(res)), squeeze=False)
    for i, (g, r) in enumerate(res.items()):
        for k, t in enumerate(targets):
            ax = axes[i][k]
            shares = r['shap_raw'][t]
            names = sorted(shares, key=lambda n: shares[n])
            y = np.arange(len(names))
            ax.barh(y, [shares[n] for n in names], color='#2e4756', label='SHAP (surrogate)')
            sim = r.get('swap', {}).get('simulator', {}).get(t)
            if sim:
                ax.plot([sim.get(n, np.nan) for n in names], y, 'o', color='#c2410c',
                        label='swap test (simulator)')
            ax.set_yticks(y, names, fontsize=7)
            title = f"{g}: {TARGET_NAMES[t]}"
            agr = r.get('agreement', {}).get(t)
            if agr:
                title += f"  (rho {agr['shap_vs_simulator']:.2f})"
            ax.set_title(title, fontsize=9)
            if i == 0 and k == 0:
                ax.legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--grains', nargs='+', default=list(MODULES), choices=list(MODULES))
    ap.add_argument('--n-background', type=int, default=40)
    ap.add_argument('--n-explain', type=int, default=80)
    ap.add_argument('--n-sim', type=int, default=30,
                    help='designs for the simulator swap test (0 = skip it)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-dir', default='outputs/shap')
    args = ap.parse_args()
    res = run(args.grains, args.n_background, args.n_explain, args.n_sim, args.workers,
              args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'shap.json'), 'w') as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(args.out_dir, 'summary.md'), 'w') as f:
        f.write(summary_md(res))
    plot(res, os.path.join(args.out_dir, 'shap.png'))
    print(summary_md(res))


if __name__ == '__main__':
    main()
