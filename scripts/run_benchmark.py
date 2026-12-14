"""
Runs the curve matcher on every benchmark curve (data/benchmark/, made by
scripts/fetch_benchmark.py) plus K950, and reports how well the model covers
curves in general: the spread of the best match error across targets, per
motor class, and which targets it handles worst.

Every target goes through the same matcher with the same settings; nothing
is tuned per target. The score is the matcher's own (nRMSE + 0.5 |impulse
error| + 0.5 |burn time error|) and its nRMSE part is reported alone too,
as the pure shape error.

Writes outputs/benchmark/<label>/results.csv, summary.md and one log per
target. Any extra arguments go to the matcher, e.g. --no-stacks or
--diameter-mm 18 250.

Usage:
    python scripts/run_benchmark.py --label knsb-v3 [matcher options]
"""
import argparse
import contextlib
import csv
import io
import json
import multiprocessing
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from design_agent import match_curve  # noqa: E402

BENCH = os.path.join(ROOT, 'data', 'benchmark')
K950 = os.path.join(ROOT, 'data', 'k950_target_curve.csv')


def targets():
    with open(os.path.join(BENCH, 'index.json')) as f:
        index = json.load(f)
    out = [(f"{m['class']} {m['manufacturer'].split()[0]} {m['designation']}",
            os.path.join(BENCH, m['file'])) for m in index]
    return out + [('K AMW K950ST (K950)', K950)]


def main():
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument('--label', default=time.strftime('%Y%m%d-%H%M'))
    own.add_argument('--only', nargs='+', default=None, help='substrings of target names')
    mine, rest = own.parse_known_args()
    args = match_curve.build_parser(target_required=False).parse_args(rest)
    case_spec, spaces = match_curve.prepare(args)
    out_dir = os.path.join(ROOT, 'outputs', 'benchmark', mine.label)
    os.makedirs(out_dir, exist_ok=True)

    todo = [t for t in targets() if not mine.only or any(o in t[0] for o in mine.only)]
    rows = []
    pool = multiprocessing.Pool(args.workers) if args.workers > 1 else None
    try:
        for i, (name, path) in enumerate(todo, 1):
            args.target_csv = path
            log = io.StringIO()
            t0 = time.time()
            with contextlib.redirect_stdout(log):
                picks = match_curve.run(args, case_spec, spaces, pool)
            safe = ''.join(c if c.isalnum() else '_' for c in name)
            with open(os.path.join(out_dir, safe + '.log'), 'w', encoding='utf-8') as f:
                f.write(log.getvalue())
            if not picks:
                rows.append({'target': name, 'best': 'none'})
                print(f"[{i}/{len(todo)}] {name}: no eligible design", flush=True)
                continue
            best = min(picks, key=lambda n: picks[n]['match']['match_error'])
            m = picks[best]['match']
            # The standard score, whatever --peak-weight the matcher ranked by,
            # so runs with different weights stay comparable.
            standard = (m['nrmse'] + 0.5 * abs(m['impulse_error'])
                        + 0.5 * abs(m['burn_time_error']))
            rows.append({'target': name, 'class': name.split()[0], 'best': best,
                         'error': standard, 'nrmse': m['nrmse'],
                         'peak_err': m['peak_thrust_error'],
                         'impulse_err': m['impulse_error'], 'burn_time_err': m['burn_time_error'],
                         'diameter_mm': picks[best]['params']['diameter'] * 1000,
                         'seconds': time.time() - t0})
            print(f"[{i}/{len(todo)}] {name}: {best} error {m['match_error']:.3f} "
                  f"(shape {m['nrmse']:.3f}), {time.time() - t0:.0f}s", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()

    keys = ['target', 'class', 'best', 'error', 'nrmse', 'peak_err', 'impulse_err',
            'burn_time_err',
            'diameter_mm', 'seconds']
    with open(os.path.join(out_dir, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    write_summary(rows, out_dir, mine.label, rest)


def write_summary(rows, out_dir, label, matcher_args):
    ok = [r for r in rows if 'error' in r]
    err = np.array([r['error'] for r in ok])
    shape = np.array([r['nrmse'] for r in ok])
    peak = np.array([abs(r['peak_err']) for r in ok])
    lines = [f"# Curve-matching benchmark: {label}", "",
             f"Matcher options: `{' '.join(matcher_args) or '(defaults)'}`", "",
             f"{len(ok)} of {len(rows)} targets matched. Score = nRMSE + 0.5|impulse err| "
             f"+ 0.5|burn time err| (the standard score, even when the matcher ranked "
             f"with --peak-weight); shape = nRMSE alone.", "",
             "| | median | mean | 90th pct | worst |", "|---|---|---|---|---|",
             f"| score | {np.median(err):.3f} | {err.mean():.3f} | "
             f"{np.percentile(err, 90):.3f} | {err.max():.3f} |",
             f"| shape | {np.median(shape):.3f} | {shape.mean():.3f} | "
             f"{np.percentile(shape, 90):.3f} | {shape.max():.3f} |",
             f"| abs peak thrust err | {np.median(peak):.3f} | {peak.mean():.3f} | "
             f"{np.percentile(peak, 90):.3f} | {peak.max():.3f} |", "",
             "| target | best design | score | shape | peak | impulse | burn time |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: r.get('error', 9)):
        if 'error' in r:
            lines.append(f"| {r['target']} | {r['best']} | {r['error']:.3f} | {r['nrmse']:.3f} "
                         f"| {100 * r['peak_err']:+.1f}% | {100 * r['impulse_err']:+.1f}% "
                         f"| {100 * r['burn_time_err']:+.1f}% |")
        else:
            lines.append(f"| {r['target']} | none eligible | | | | | |")
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(out_dir, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    print('\n' + text)


if __name__ == '__main__':
    main()
