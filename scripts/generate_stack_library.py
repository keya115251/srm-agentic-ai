"""
Pre-simulated library of mixed grain stacks, the stack counterpart of the
single-grain LHS sweeps, so design_agent/match_curve.py can screen stacks
against any target in seconds instead of simulating them per target.

For every layout (default: the lone EndBurner and every 2- and 3-segment
ordering of BATES, Finocyl, Star and EndBurner with an EndBurner only at the
head end, 49 layouts) --n Latin hypercube shapes are drawn from
design_agent/stacks.py's StackSpace and simulated at 60-100 mm. Size does not
matter: a curve scales exactly to any diameter (simulator_bridge/scaling.py),
and the matcher sizes each one to the target's impulse.

Resumable like the LHS sweeps: the job list is fixed by (layouts, n, seed),
each result is written and flushed as it finishes, and rerunning the same
command after a stop runs only what is missing (a half-written last line is
dropped). Progress is printed every 15 s and written to
data/raw/stack_library_progress.json. --restart starts over.

Usage:
    PYTHONPATH=<openMotor>;<repo> python scripts/generate_stack_library.py --n 150
"""
import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import design_agent.stacks as stacks
from simulator_bridge.propellants import add_propellant_arg, apply_propellant_arg, library_dir
from simulator_bridge.provenance import current_propellant, read_sweep_meta, write_sweep_meta

RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'data', 'raw')
DEFAULT_OUT = os.path.join(RAW_DIR, 'stack_library.jsonl')  # KNSB's


def default_out() -> str:
    return os.path.join(library_dir(), 'stack_library.jsonl')
# Shapes are simulated at the single-grain sweeps' sizes.
LIBRARY_DIAMETER = (0.06, 0.10)


SPACE_VERSION = 2  # 2: + EndBurner segments; bump when design_agent/stacks.py's space changes


def library_spec(n, segments, seed) -> dict:
    return {'n': n, 'segments': list(segments), 'seed': seed, 'space': SPACE_VERSION,
            'propellant': current_propellant()}


def jobs_for(layouts, n, seed):
    env = stacks.StackEnvelope(diameter=LIBRARY_DIAMETER)
    jobs = []
    for li, layout in enumerate(layouts):
        name = '-'.join(layout)
        for i, p in enumerate(stacks.StackSpace(layout, env).sample(n, seed + li)):
            jobs.append((f'{name}#{i}', name, p))
    return jobs


def run_one(job):
    sample_id, layout, params = job
    warnings.filterwarnings('ignore')
    rec = {'sample_id': sample_id, 'layout': layout, 'params': params}
    try:
        s = stacks.StackSpace(stacks.parse_layout(layout)).simulate(params)
        rec.update(success=True, alerts=s['alerts'], peak_pressure=s['peak_pressure'],
                   total_impulse=s['total_impulse'], burn_time=s['burn_time'],
                   time=[round(v, 6) for v in s['time']],
                   thrust=[round(v, 6) for v in s['thrust']])
    except Exception as e:
        rec.update(success=False, error=str(e))
    return rec


def read_done(path):
    done = []
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            if not line.endswith('\n'):
                break
            try:
                done.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=150, help='shapes per layout')
    parser.add_argument('--segments', nargs='+', type=int, default=[1, 2, 3])
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument('--out', default=None,
                        help='default: <propellant library dir>/stack_library.jsonl')
    parser.add_argument('--restart', action='store_true')
    add_propellant_arg(parser)
    args = parser.parse_args()
    apply_propellant_arg(args)
    args.out = args.out or default_out()

    layouts = stacks.default_layouts(tuple(args.segments))
    spec = library_spec(args.n, args.segments, args.seed)
    progress_out = os.path.splitext(args.out)[0] + '_progress.json'
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    done = []
    meta = read_sweep_meta(args.out)
    if os.path.exists(args.out) and not args.restart:
        same = all(meta.get(k) == v for k, v in spec.items())
        if meta.get('complete') and same:
            print(f"{args.out} is already complete; --restart to redo it.")
            return
        if not same:
            sys.exit(f"{args.out} was made with {meta or 'an older generator'}, not {spec}; "
                     f"use --restart or --out.")
        done = read_done(args.out)
    write_sweep_meta(args.out, **{k: v for k, v in spec.items() if k != 'propellant'},
                     complete=False)
    with open(args.out, 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in done)

    done_ids = {r['sample_id'] for r in done}
    all_jobs = jobs_for(layouts, args.n, args.seed)
    jobs = [j for j in all_jobs if j[0] not in done_ids]
    n_ok = sum(r['success'] for r in done)
    n_fail = len(done) - n_ok
    print(f"Stack library: {len(layouts)} layouts x {args.n} shapes = {len(all_jobs)} sims "
          f"({current_propellant()}, workers={args.workers}) -> {args.out}"
          + (f"\n  resuming: {len(done)} already done, {len(jobs)} to go" if done else ''),
          flush=True)

    t0, last = time.time(), 0.0
    with open(args.out, 'a') as f, Pool(args.workers) as pool:
        for i, rec in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2), 1):
            f.write(json.dumps(rec) + '\n')
            f.flush()
            n_ok += rec['success']
            n_fail += not rec['success']
            now = time.time()
            if now - last >= 15 or i == len(jobs):
                last = now
                total_done = len(done) + i
                rate = i / (now - t0)
                eta = (len(jobs) - i) / rate / 60 if rate > 0 else float('nan')
                tmp = progress_out + '.tmp'
                with open(tmp, 'w') as pf:
                    json.dump({'grain': 'Stack', 'done': total_done, 'total': len(all_jobs),
                               'ok': n_ok, 'failed': n_fail, 'eta_min': round(eta, 1)}, pf)
                os.replace(tmp, progress_out)
                print(f"  [{time.strftime('%H:%M:%S')}] Stack {total_done}/{len(all_jobs)} "
                      f"({100 * total_done / len(all_jobs):.0f}%, {n_ok} ok, {n_fail} failed, "
                      f"{rate:.1f} sims/s, ~{eta:.1f} min left)", flush=True)

    write_sweep_meta(args.out, **{k: v for k, v in spec.items() if k != 'propellant'},
                     complete=True)
    print(f"\nWrote {n_ok + n_fail} stack simulations ({n_ok} ok) to {args.out}")


if __name__ == '__main__':
    main()
