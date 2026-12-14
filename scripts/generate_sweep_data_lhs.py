"""
Latin hypercube data generator for any of the four grain types. Replaces
independent random draws (generate_sweep_data_random.py and the per-grain
generators) with a Latin hypercube design: every input dimension is split
into n equal strata and each stratum is sampled exactly once, so the design
space is covered evenly instead of leaving the clumps and gaps that random
sampling leaves at the same sample count.

The search space is the same one the existing generators and
design_agent/search_multigrain.py use - each grain's bounds and decoder are
taken from search_multigrain.GRAINS, so dependent dimensions (core diameter,
fin length, point length...) are still sampled as fractions of the room
available to them, and integer dimensions (numFins, numPoints) get an equal
share of the unit interval each.

The propellant (simulator_bridge/common.py DEFAULT_PROPELLANT) is recorded
in a <stem>_meta.json sidecar.

Besides the usual summary CSV (same columns as the other generators, plus
sample_id), each simulation's full time/thrust/pressure/Kn curve is written to
a sidecar JSON-lines file keyed by sample_id. The surrogates only use the
scalars today, but a surrogate that predicts whole curves (needed to fit an
arbitrary target curve) can be trained from the same runs without
re-simulating.

Resumable: the sample list is fixed by (grain, n, seed), rows and curves
are flushed as each simulation finishes, and <stem>_meta.json records
whether the sweep completed. Running the same command again after a stop
(crash, closed laptop, Ctrl+C) skips every sample already written and runs
the rest; a half-written last line is dropped and redone. --restart starts
over. Progress (done, rate, time left) is printed every 15 s and written to
<stem>_progress.json for anything watching the run.

Usage:
    PYTHONPATH=<path to openMotor>:<repo root> python scripts/generate_sweep_data_lhs.py --grain star --n 5000
    # -> data/raw/star_sweep_lhs.csv and data/raw/star_sweep_lhs_curves.jsonl
"""
import argparse
import csv
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from design_agent.search_multigrain import GRAINS, SPACE_VERSION
from simulator_bridge.propellants import add_propellant_arg, apply_propellant_arg, library_dir
from simulator_bridge.provenance import current_propellant, read_sweep_meta, write_sweep_meta
from structural_tools.casing import check_structure

RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'data', 'raw')
GRAIN_NAMES = {name.lower(): name for name in GRAINS}
OUTPUTS = ['success', 'burn_time', 'peak_thrust', 'total_impulse',
           'peak_pressure', 'peak_kn', 'n_alerts', 'alerts', 'error',
           'struct_ok', 'struct_min_margin', 'struct_failed']


def structural_columns(params: dict, peak_pressure: float) -> dict:
    """Structural verdict for the default case hardware (see
    structural_tools/casing.py). Recorded as a flag, not used to drop rows:
    the surrogates model ballistics, which don't depend on the case."""
    st = check_structure(params, peak_pressure)
    return {'struct_ok': st['ok'], 'struct_min_margin': round(st['min_margin'], 4),
            'struct_failed': '; '.join(st['failed'])}


def lhs_params(grain_name: str, n: int, seed: int) -> list:
    """n Latin hypercube samples, decoded into wrapper params. random-cd
    optimization shuffles the strata to lower the design's discrepancy, so
    the points are also spread well in 2-D projections, not only per axis."""
    grain = GRAINS[grain_name]
    lo, hi = np.array(grain.bounds).T
    unit = qmc.LatinHypercube(d=len(lo), optimization='random-cd', seed=seed).random(n)
    return [grain.decode(lo + u * (hi - lo)) for u in unit]


def run_one(job):
    grain_name, sample_id, params = job
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    row = {'sample_id': sample_id, **params}
    curve = None
    try:
        s = GRAINS[grain_name].simulate(params)
        row.update({
            'success': s['success'], 'burn_time': s['burn_time'],
            'peak_thrust': s['peak_thrust'], 'total_impulse': s['total_impulse'],
            'peak_pressure': s['peak_pressure'], 'peak_kn': s['peak_kn'],
            'n_alerts': len(s['alerts']), 'alerts': '; '.join(s['alerts']), 'error': '',
            **structural_columns(params, s['peak_pressure']),
        })
        curve = {'sample_id': sample_id,
                 **{k: [round(v, 6) for v in s[k]]
                    for k in ('time', 'thrust', 'pressure', 'kn')}}
    except Exception as e:
        row.update({k: '' for k in OUTPUTS})
        row.update({'success': False, 'error': str(e)})
    return row, curve


def sweep_spec(grain_name: str, n: int, seed: int) -> dict:
    """What a finished sweep must match to be reused or resumed."""
    return {'grain': grain_name, 'n': n, 'seed': seed, 'space': SPACE_VERSION,
            'propellant': current_propellant()}


def _read_done(out: str, curves_out: str):
    """Rows and curves already written by an earlier, interrupted run. A
    sample counts as done if its CSV row is complete and, for a successful
    simulation, its curve is too; a half-written last line (the process
    stopped mid-write) or a row whose curve never got written is dropped and
    that sample runs again."""
    with open(out, newline='') as f:
        text = f.read()
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith(('\n', '\r')):
        lines = lines[:-1]
    rows = list(csv.DictReader(lines))
    curves = {}
    if os.path.exists(curves_out):
        with open(curves_out) as fc:
            for line in fc:
                try:
                    c = json.loads(line)
                except json.JSONDecodeError:
                    continue
                curves[int(c['sample_id'])] = line if line.endswith('\n') else line + '\n'
    done = {}
    for r in rows:
        try:
            sid = int(r['sample_id'])
        except (TypeError, ValueError):
            continue
        if r.get('success') in ('True', 'False') and (r['success'] == 'False' or sid in curves):
            done[sid] = r
    return done, {sid: curves[sid] for sid in done if sid in curves}


def _write_progress(path: str, **fields):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump({**fields, 'updated': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--grain', required=True, choices=list(GRAIN_NAMES))
    parser.add_argument('--n', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument('--out', default=None,
                        help='CSV path (default <propellant library dir>/<grain>_sweep_lhs.csv; '
                             'data/raw for KNSB); the '
                             'curves go next to it with a _curves.jsonl suffix')
    parser.add_argument('--restart', action='store_true',
                        help='discard an unfinished sweep at --out and start over (by default '
                             'an unfinished sweep with the same grain, n, seed and propellant '
                             'is resumed where it stopped)')
    add_propellant_arg(parser)
    args = parser.parse_args()
    apply_propellant_arg(args)

    grain_name = GRAIN_NAMES[args.grain]
    out = args.out or os.path.join(library_dir(), f'{args.grain}_sweep_lhs.csv')
    stem = os.path.splitext(out)[0]
    curves_out, progress_out = stem + '_curves.jsonl', stem + '_progress.json'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    spec = sweep_spec(grain_name, args.n, args.seed)

    # The sample list is deterministic in (grain, n, seed), so an interrupted
    # sweep is resumed by running only the sample ids it has not written yet.
    all_params = lhs_params(grain_name, args.n, args.seed)
    fieldnames = ['sample_id'] + list(all_params[0]) + OUTPUTS
    done, done_curves = {}, {}
    meta = read_sweep_meta(out)
    if os.path.exists(out) and not args.restart:
        same = all(meta.get(k) == v for k, v in spec.items())
        if meta.get('complete') and same:
            print(f"{out} is already complete ({args.n} samples); --restart to redo it.")
            return
        if not same:
            sys.exit(f"{out} exists but was made with {meta or 'an older generator'}, not "
                     f"{spec}; use --restart to overwrite it or --out for a new file.")
        done, done_curves = _read_done(out, curves_out)
    # Rewrite what is kept (dropping half-written lines), then append.
    write_sweep_meta(out, **{k: v for k, v in spec.items() if k != 'propellant'},
                     complete=False)
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sid in sorted(done):
            writer.writerow({k: done[sid].get(k, '') for k in fieldnames})
    with open(curves_out, 'w') as fc:
        fc.writelines(done_curves[sid] for sid in sorted(done_curves))

    jobs = [(grain_name, i, p) for i, p in enumerate(all_params) if i not in done]
    n_ok = len(done_curves)
    n_fail = len(done) - n_ok
    resumed = len(done)
    print(f"{grain_name}: {args.n} Latin hypercube samples (seed={args.seed}, "
          f"{current_propellant()}, workers={args.workers}) -> {out}"
          + (f"\n  resuming: {resumed} already done, {len(jobs)} to go" if resumed else ''),
          flush=True)

    t0 = time.time()
    last_report = 0.0
    with open(out, 'a', newline='') as f, open(curves_out, 'a') as fc, \
            Pool(args.workers) as pool:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        for i, (row, curve) in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2), 1):
            # Curve first: a row is only "done" on resume if its curve exists.
            if curve is not None:
                fc.write(json.dumps(curve) + '\n')
                fc.flush()
                n_ok += 1
            else:
                n_fail += 1
            writer.writerow(row)
            f.flush()
            now = time.time()
            if now - last_report >= 15 or i == len(jobs):
                last_report = now
                elapsed = now - t0
                total_done = resumed + i
                rate = i / elapsed if elapsed > 0 else 0.0
                eta_min = (len(jobs) - i) / rate / 60 if rate > 0 else float('nan')
                _write_progress(progress_out, grain=grain_name, done=total_done, total=args.n,
                                ok=n_ok, failed=n_fail, rate_per_s=round(rate, 2),
                                eta_min=round(eta_min, 1))
                print(f"  [{time.strftime('%H:%M:%S')}] {grain_name} {total_done}/{args.n} "
                      f"({100 * total_done / args.n:.0f}%, {n_ok} ok, {n_fail} failed, "
                      f"{rate:.1f} sims/s, ~{eta_min:.1f} min left)", flush=True)

    # Records the propellant, so match_curve.py and the surrogate trainers can
    # tell this sweep from one made before a propellant change.
    write_sweep_meta(out, **{k: v for k, v in spec.items() if k != 'propellant'},
                     complete=True)
    _write_progress(progress_out, grain=grain_name, done=args.n, total=args.n, ok=n_ok,
                    failed=n_fail, rate_per_s=0, eta_min=0, complete=True)
    print(f"\nWrote {n_ok + n_fail} rows to {out} and {n_ok} curves to {curves_out}")


if __name__ == '__main__':
    main()
