"""
Regenerates every Latin hypercube sweep (four grains, training and holdout)
and the mixed-stack library with the simulator's current propellant and
search spaces, then retrains the four surrogates and scores each on its
holdout. Sweeps made with another propellant or search space are moved to
data/raw/archive/ first. One command, safe to rerun: each sweep
resumes where it stopped (scripts/generate_sweep_data_lhs.py) and a finished
one is skipped, so after a crash, a reboot or Ctrl+C just run it again.

Everything printed is also appended to data/raw/regenerate_log.txt, and each
sweep keeps a <stem>_progress.json, so progress can be followed live.

Usage (from the repo root, with openMotor on PYTHONPATH):
    python scripts/regenerate_all.py
    python scripts/regenerate_all.py --grains star bates --n 5000 --holdout-n 500
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')
LOG = os.path.join(RAW, 'regenerate_log.txt')
TRAINERS = {'bates': 'surrogate/train_surrogate.py',
            'finocyl': 'surrogate/train_finocyl_surrogate.py',
            'hybrid': 'surrogate/train_hybrid_surrogate.py',
            'star': 'surrogate/train_star_surrogate.py'}
MODELS = {'bates': 'surrogate/surrogate_model.joblib',
          'finocyl': 'surrogate/finocyl_surrogate_model.joblib',
          'hybrid': 'surrogate/hybrid_surrogate_model.joblib',
          'star': 'surrogate/star_surrogate_model.joblib'}


def log(line: str):
    stamped = line if line.startswith('  [') else f"[{time.strftime('%H:%M:%S')}] {line}"
    print(stamped, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(stamped + '\n')


def run(cmd):
    log('$ ' + ' '.join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd))
    env = {**os.environ, 'PYTHONWARNINGS': 'ignore', 'PYTHONUNBUFFERED': '1'}
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    for line in p.stdout:
        line = line.rstrip()
        if line:
            log(line if line.startswith('  [') else '    ' + line)
    if p.wait() != 0:
        log(f'FAILED with exit code {p.returncode}; rerun this script to resume.')
        sys.exit(p.returncode)


def archive_if_outdated(out: str, expected: dict):
    """An existing sweep made with another propellant, search space or
    sample count is moved to data/raw/archive/<time>/ instead of being
    overwritten, so the new one can be generated (or an unfinished matching
    one resumed)."""
    sys.path.insert(0, ROOT)
    from simulator_bridge.provenance import read_sweep_meta
    if not os.path.exists(out):
        return
    meta = read_sweep_meta(out)
    if all(meta.get(k) == v for k, v in expected.items()):
        return
    dest = os.path.join(RAW, 'archive', time.strftime('%Y%m%d-%H%M%S'))
    os.makedirs(dest, exist_ok=True)
    stem = os.path.splitext(out)[0]
    for f in glob.glob(stem + '*'):
        if os.path.splitext(f)[0] in (stem, stem + '_curves', stem + '_meta', stem + '_progress'):
            shutil.move(f, dest)
    log(f"Archived outdated {os.path.basename(out)} ({meta or 'no metadata'}) to {dest}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--grains', nargs='+', default=list(TRAINERS), choices=list(TRAINERS))
    parser.add_argument('--n', type=int, default=5000)
    parser.add_argument('--holdout-n', type=int, default=500)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument('--stack-n', type=int, default=150,
                        help='shapes per stack layout in the stack library (0 = skip it)')
    parser.add_argument('--skip-training', action='store_true')
    parser.add_argument('--propellant', default=None,
                        help='build this propellant\'s design library (default KNSB). Only '
                             'KNSB\'s sweeps train the surrogates; for any other propellant '
                             'the sweeps and stack library are built and training is skipped')
    args = parser.parse_args()
    global RAW
    sys.path.insert(0, ROOT)
    from simulator_bridge.propellants import DEFAULT, library_dir, set_propellant
    if args.propellant:
        prop = set_propellant(args.propellant)  # inherited by every subprocess
        RAW = library_dir(prop)
        if prop != DEFAULT:
            args.skip_training = True
        log(f"=== Propellant {prop}: library in {os.path.relpath(RAW, ROOT)} ===")
    os.makedirs(RAW, exist_ok=True)
    py, gen = sys.executable, os.path.join(ROOT, 'scripts', 'generate_sweep_data_lhs.py')
    sys.path.insert(0, ROOT)
    from scripts.generate_sweep_data_lhs import GRAIN_NAMES, sweep_spec
    from scripts.generate_stack_library import library_spec
    STACK_OUT = os.path.join(RAW, 'stack_library.jsonl')

    log(f"=== Regenerating sweeps for {', '.join(args.grains)} ===")
    for grain in args.grains:
        for suffix, n, seed in (('', args.n, 42), ('_holdout', args.holdout_n, 4242)):
            out = os.path.join(RAW, f'{grain}_sweep_lhs{suffix}.csv')
            archive_if_outdated(out, sweep_spec(GRAIN_NAMES[grain], n, seed))
            run([py, gen, '--grain', grain, '--n', str(n), '--seed', str(seed),
                 '--workers', str(args.workers), '--out', out])

    if args.stack_n > 0:
        archive_if_outdated(STACK_OUT, library_spec(args.stack_n, [1, 2, 3], 7))
        run([py, os.path.join(ROOT, 'scripts', 'generate_stack_library.py'),
             '--n', str(args.stack_n), '--workers', str(args.workers), '--out', STACK_OUT])

    if args.skip_training:
        return
    log('=== Retraining surrogates ===')
    for grain in args.grains:
        run([py, os.path.join(ROOT, TRAINERS[grain])])
        run([py, os.path.join(ROOT, 'surrogate', 'compare_surrogates.py'), '--grain', grain,
             '--holdout', os.path.join(RAW, f'{grain}_sweep_lhs_holdout.csv'),
             '--models', os.path.join(ROOT, MODELS[grain])])
    log('=== All done ===')


if __name__ == '__main__':
    main()
