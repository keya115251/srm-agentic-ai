"""
Regenerates every Latin hypercube sweep (four grains, training and holdout)
with the simulator's current propellant, then retrains the four surrogates
and scores each on its holdout. One command, safe to rerun: each sweep
resumes where it stopped (scripts/generate_sweep_data_lhs.py) and a finished
one is skipped, so after a crash, a reboot or Ctrl+C just run it again.

Everything printed is also appended to data/raw/regenerate_log.txt, and each
sweep keeps a <stem>_progress.json, so progress can be followed live.

Usage (from the repo root, with openMotor on PYTHONPATH):
    python scripts/regenerate_all.py
    python scripts/regenerate_all.py --grains star bates --n 5000 --holdout-n 500
"""
import argparse
import os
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--grains', nargs='+', default=list(TRAINERS), choices=list(TRAINERS))
    parser.add_argument('--n', type=int, default=5000)
    parser.add_argument('--holdout-n', type=int, default=500)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument('--skip-training', action='store_true')
    args = parser.parse_args()
    os.makedirs(RAW, exist_ok=True)
    py, gen = sys.executable, os.path.join(ROOT, 'scripts', 'generate_sweep_data_lhs.py')

    log(f"=== Regenerating sweeps for {', '.join(args.grains)} ===")
    for grain in args.grains:
        for suffix, n, seed in (('', args.n, 42), ('_holdout', args.holdout_n, 4242)):
            out = os.path.join(RAW, f'{grain}_sweep_lhs{suffix}.csv')
            run([py, gen, '--grain', grain, '--n', str(n), '--seed', str(seed),
                 '--workers', str(args.workers), '--out', out])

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
