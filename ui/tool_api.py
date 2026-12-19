"""
Back end of the design tool page (ui/tool.html): turns the real tools'
outputs into what the page draws, and runs the tools as jobs.

  match     design_agent/match_curve.py   results.json -> ranked designs
  explain   design_agent/explain.py       facts.json, curves.json
  diagnose  diagnostic_agent/diagnose.py  diagnosis.json, curves.json, advice.json

Every run lives in ui/runs/<date-time>/ like the Streamlit pages' runs, so
both interfaces open the same runs.
"""
import csv
import json
import os
import subprocess
import sys
import threading
import time
import uuid
import warnings
from datetime import datetime

import numpy as np

warnings.filterwarnings('ignore')

UI_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(UI_DIR)
RUNS_DIR = os.path.join(UI_DIR, 'runs')
for _p in (UI_DIR, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

def workers(cap: int) -> int:
    """Worker processes for a job: SRM_TOOL_WORKERS if set, else up to `cap`
    and leaving two cores free. Each worker loads numpy, scipy and the
    simulator, so too many run Windows out of page file."""
    env = os.environ.get('SRM_TOOL_WORKERS')
    if env:
        return max(1, int(env))
    return max(1, min(cap, (os.cpu_count() or 2) - 2))


ERODE_ENV = 'erosive_k=0.5,erosive_g=700,throat_erosion=2e-11'


# ---------- converting matcher results ----------

def display_name(grain: str) -> str:
    """'Stack Finocyl-BATES' -> 'Finocyl–BATES', 'EndBurner' -> 'End-burner'."""
    name = grain[6:] if grain.startswith('Stack ') else grain
    return name.replace('EndBurner', 'End-burner').replace('-', '–').replace('End–burner', 'End-burner')


def found_by(source: str) -> str:
    s = source or ''
    base = ('whole-curve surrogate' if s.startswith('curve-model') else
            'stack library' if 'stack' in s else 'library screen' if s.startswith('library') else s.split('#')[0])
    tail = []
    if 'refined' in s or 'nm' in s:
        tail.append('refined')
    if 'buildable' in s:
        tail.append('snapped to buildable sizes')
    return ', '.join([base, 'simulated'] + tail)


def _sim(params, propellant):
    from simulator_bridge.detailed import as_stack
    from simulator_bridge.propellants import set_propellant
    from simulator_bridge.stack_motor import run_stack_sim
    if propellant:
        set_propellant(propellant)
    return run_stack_sim(as_stack(params))


def design_of(r: dict, ideal_d: float = None, band: dict = None, erosive: bool = False) -> dict:
    """One matcher result as the page's design object."""
    from simulator_bridge.detailed import as_stack
    p = r['params']
    stack = as_stack(p)
    D = p['diameter'] * 1000
    try:
        if erosive:
            os.environ['SRM_PHYSICS'] = ERODE_ENV
        sim = _sim(p, r.get('propellant'))
        t, f = np.asarray(sim['time'], float), np.asarray(sim['thrust'], float)
        pres, kn = np.asarray(sim['pressure'], float) / 1e6, np.asarray(sim['kn'], float)
    except Exception:
        t, f = np.asarray(r['time'], float), np.asarray(r['thrust'], float)
        pres = f / max(f.max(), 1e-9) * r['peak_pressure'] / 1e6
        kn = np.zeros_like(f)
    finally:
        os.environ.pop('SRM_PHYSICS', None)
    m = r['match']
    d = {
        'name': display_name(r['grain']), 'grain': r['grain'], 'stage': r['stage'],
        'segs': [{'type': s['type'], 'inh': int(s.get('inhibitedEnds', 0))} for s in stack['segments']],
        'lens': [s['length'] * 1000 / (0.55 * D) for s in stack['segments']],
        'curve': {'t': t.tolist(), 'f': f.tolist()}, 'pressure': pres.tolist(), 'kn': kn.tolist(),
        'm': {'err': m['match_error'], 'nrmse': m['nrmse'], 'ie': m['impulse_error'],
              'be': m['burn_time_error'], 'pe': m.get('peak_thrust_error', 0.0),
              'impulse': m['impulse'], 'burn': m['burn_time']},
        'peak': r['peak_pressure'] / 1e6, 'D': D, 'throat': p['throat'] / p['diameter'],
        'expansion': (p['exit'] / p['throat']) ** 2, 'built': r['stage'] == 'buildable',
        'idealD': ideal_d or D, 'found': found_by(r.get('source', '')), 'source': r.get('source', ''),
        'alerts': r.get('alerts', []), 'params': p, 'propellant': r.get('propellant'),
    }
    if band is not None:
        def trio(k, scale=1.0):
            v = band[k]
            return [v['p50'] * scale, v['p5'] * scale, v['p95'] * scale]
        d['bands'] = {'G': band['time'], 'lo': band['thrust_p5'], 'hi': band['thrust_p95'], 'n': band['n'],
                      'st': {'I': trio('impulse'), 'tb': trio('burn_time'), 'F': trio('peak_thrust'),
                             'P': trio('peak_pressure', 1e-6), 'x': trio('match_error')},
                      'broke': band['bad_fraction']}
    return d


def designs_from(results: list, erosive: bool = False, top: int = 10) -> dict:
    """{'ideal': [...], 'built': [...]}, each best first, the best `top` of
    each (every design is re-simulated for pressure and Kn, about 0.3 s
    each). A design with no buildable version appears in 'built' with its
    ideal sizes."""
    ideal, built = {}, {}
    for r in results:
        if 'match' not in r or r.get('penalty', 0) > 0:
            continue
        pool = built if r['stage'] == 'buildable' else ideal
        cur = pool.get(r['grain'])
        if cur is None or r['match']['match_error'] < cur['match']['match_error']:
            pool[r['grain']] = r
    bands = {r['grain']: r for r in results if r.get('stage') == 'error_bands'}
    err = lambda r: r['match']['match_error']
    best = {g: built.get(g, r) for g, r in ideal.items()}
    best.update({g: r for g, r in built.items() if g not in best})
    cache = {}

    def conv(r):
        k = (r['grain'], r['stage'])
        if k not in cache:
            ideal_d = ideal[r['grain']]['params']['diameter'] * 1000 if (
                r['stage'] == 'buildable' and r['grain'] in ideal) else None
            cache[k] = design_of(r, ideal_d, bands.get(r['grain']) if r['stage'] == 'buildable' else None,
                                 erosive)
        return cache[k]
    out_ideal = [conv(r) for r in sorted(ideal.values(), key=err)[:top]]
    out_built = [conv(r) for r in sorted(best.values(), key=err)[:top]]
    return {'ideal': out_ideal, 'built': out_built}


def read_target(path):
    t, f = [], []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            row = {k.strip().lower().split('(')[0].strip(): v for k, v in row.items()}
            t.append(float(row['time']))
            f.append(float(row['thrust']))
    return {'t': t, 'f': f}


def list_runs():
    out = []
    if not os.path.isdir(RUNS_DIR):
        return out
    for d in sorted(os.listdir(RUNS_DIR), reverse=True):
        p = os.path.join(RUNS_DIR, d)
        if not os.path.isdir(p) or not os.path.exists(os.path.join(p, 'target.csv')):
            continue  # loose files (the Streamlit page's _params.json), diagnoses
        if not any(f.startswith('results') and f.endswith('.json') for f in os.listdir(p)
                   if os.path.isfile(os.path.join(p, f))):
            continue
        try:
            with open(os.path.join(p, 'settings.json')) as f:
                s = json.load(f)
        except (OSError, ValueError):
            s = {}
        try:
            when = f"{datetime.strptime(d, '%Y%m%d-%H%M%S'):%d %b %H:%M}"
        except ValueError:
            continue
        out.append({'id': d, 'label': f"{when}  {s.get('target', '')}", 'inputs': s.get('inputs')})
    return out


def load_run(run_id: str) -> dict:
    """The run as the page draws it, cached in tool_view.json beside the
    results (re-simulating every listed design takes a few seconds)."""
    d = os.path.join(RUNS_DIR, run_id)
    cache = os.path.join(d, 'tool_view.json')
    stamp = max(os.path.getmtime(os.path.join(d, n)) for n in os.listdir(d)
                if n.startswith('results') and n.endswith('.json'))
    if os.path.exists(cache) and os.path.getmtime(cache) >= stamp:
        with open(cache) as f:
            return json.load(f)
    out = _load_run(run_id)
    with open(cache, 'w') as f:
        json.dump(out, f, default=float)
    return out


def _load_run(run_id: str) -> dict:
    d = os.path.join(RUNS_DIR, run_id)
    with open(os.path.join(d, 'settings.json')) as f:
        settings = json.load(f)
    erosive = bool((settings.get('inputs') or {}).get('erosive'))
    runs = []
    for name in sorted(os.listdir(d)):
        if name.startswith('results') and name.endswith('.json'):
            with open(os.path.join(d, name)) as f:
                res = json.load(f)
            prop = next((r.get('propellant') for r in res if r.get('propellant')), None) or 'KNSB'
            ds = designs_from(res, erosive)
            if ds['ideal']:
                runs.append({'prop': prop, **ds})
    runs.sort(key=lambda u: u['built'][0]['m']['err'])
    return {'id': run_id, 'label': settings.get('target', ''), 'inputs': settings.get('inputs'),
            'target': read_target(os.path.join(d, 'target.csv')), 'runs': runs}


# ---------- explanations and diagnoses ----------

def slug(text):
    return ''.join(c if c.isalnum() else '_' for c in text).strip('_')[:60] or 'design'


def _same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def find_explanation(run_id, grain, params):
    import glob
    base = os.path.join(RUNS_DIR, run_id)
    for path in glob.glob(os.path.join(base, 'explain*', 'facts.json')) + \
            glob.glob(os.path.join(base, 'explain*', '*', 'facts.json')):
        try:
            with open(path) as f:
                facts = json.load(f)
        except (OSError, ValueError):
            continue
        if facts.get('name') == grain and (params is None or _same(facts.get('design'), params)):
            return os.path.dirname(path)
    return None


def load_explanation(folder):
    def j(name):
        p = os.path.join(folder, name)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)
    facts = j('facts.json')
    facts.pop('report', None)
    curves = j('curves.json')
    if curves is None:
        from simulator_bridge.detailed import as_stack, segment_labels, simulate_detailed
        d = simulate_detailed(facts['design'])
        curves = {'time': d['time'].tolist(), 'thrust': d['thrust'].tolist(), 'kn': d['kn'].tolist(),
                  'pressure': d['pressure'].tolist(),
                  'segments': segment_labels(as_stack(facts['design'])),
                  'seg_area_cm2': (np.asarray(d['seg_area']) * 1e4).T.tolist()}
    return {'facts': facts, 'curves': curves}


def load_diagnosis(folder):
    out = {}
    for name in ('diagnosis', 'curves', 'advice', 'meta'):
        p = os.path.join(folder, name + '.json')
        if os.path.exists(p):
            with open(p) as f:
                out[name] = json.load(f)
    from diagnostic_agent.diagnose import describe_faults
    for h in out['diagnosis']['ranked']:
        h['described'] = describe_faults(h['faults'])
    if out.get('meta', {}).get('injected') is not None:
        out['meta']['injected_text'] = describe_faults(out['meta']['injected'])
    return out


def synthetic_firing(params, fault, value, seed, propellant=None):
    """A fake stand recording of the design with one fault (as
    scripts/diagnostic_benchmark.py makes them): build tolerances, a random
    burn rate offset, 15 ms sensor lag, 1% noise, 200 Hz."""
    import importlib.util
    from simulator_bridge.propellants import set_propellant
    if propellant:
        set_propellant(propellant)
    spec = importlib.util.spec_from_file_location(
        'diagnostic_benchmark', os.path.join(ROOT, 'scripts', 'diagnostic_benchmark.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(int(seed))
    faults_in = {} if not fault else {fault: (int(value) if fault == 'inhibitor_failure' else float(value))}
    meas, faults = mod.fake_firing(params, faults_in, rng)
    return meas, faults


# ---------- jobs ----------

JOBS = {}
_LOCK = threading.Lock()


def _tail(path, n=1):
    try:
        with open(path, errors='replace') as f:
            lines = [l.rstrip() for l in f.readlines() if l.strip()]
        return lines[-n:]
    except OSError:
        return []


def start_job(kind, cmd, log_path, finish, env=None):
    """Runs cmd in the background; finish() builds the result when it exits 0."""
    jid = uuid.uuid4().hex[:10]
    job = {'id': jid, 'kind': kind, 'state': 'running', 'started': time.time(), 'log': log_path,
           'result': None, 'error': None}
    with _LOCK:
        JOBS[jid] = job

    def work():
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, 'w') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, 'PYTHONUNBUFFERED': '1', **(env or {})})
            job['proc'] = proc
            code = proc.wait()
        if code != 0:
            job['state'], job['error'] = 'failed', '\n'.join(_tail(log_path, 12))
            return
        try:
            job['result'] = finish()
            job['state'] = 'done'
        except Exception as e:  # report, don't hang the page
            job['state'], job['error'] = 'failed', f'{type(e).__name__}: {e}'
    threading.Thread(target=work, daemon=True).start()
    return jid


def job_status(jid):
    job = JOBS.get(jid)
    if job is None:
        return {'state': 'unknown'}
    return {'state': job['state'], 'kind': job['kind'], 'elapsed': time.time() - job['started'],
            'log': _tail(job['log'], 3), 'result': job['result'], 'error': job['error']}


def start_match(req):
    """req: target {t, f}, label, inputs {...}, props [..], peak, erosive, build,
    mc_runs, refine, workers."""
    run_id = datetime.now().strftime('%Y%m%d-%H%M%S')
    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, 'target.csv'), 'w') as f:
        f.write('time,thrust\n')
        for a, b in zip(req['target']['t'], req['target']['f']):
            f.write(f'{float(a):.5f},{float(b):.4f}\n')
    n_workers = int(req.get('workers') or workers(6))
    cmd = [sys.executable, '-u', os.path.join(ROOT, 'design_agent', 'match_curve.py'),
           '--target-csv', os.path.join(run_dir, 'target.csv'),
           '--save-json', os.path.join(run_dir, 'results.json'),
           '--refine', str(int(req.get('refine', 1))),
           '--refine-evals', str(int(req.get('refine_evals', 40))),
           '--stack-samples', str(int(req.get('stack_samples', 48))),
           '--mc-runs', str(int(req.get('mc_runs', 200))),
           '--workers', str(n_workers),
           '--explain', os.path.join(run_dir, 'explain'),
           '--propellant', *(req.get('props') or ['KNSB'])]
    if req.get('cls'):
        cmd += ['--motor-class', req['cls']]
    if req.get('peak'):
        cmd += ['--peak-weight', '0.5']
    if req.get('erosive'):
        cmd += ['--erosive-k', '0.5', '--throat-erosion', '2e-11']
    if req.get('max_pressure'):
        cmd += ['--max-pressure', str(float(req['max_pressure']) * 1e6)]
    with open(os.path.join(run_dir, 'settings.json'), 'w') as f:
        json.dump({'target': req.get('label', ''), 'command': cmd, 'inputs': req.get('inputs'),
                   'max_pressure_mpa': req.get('max_pressure') or 0}, f, indent=1)
    return start_job('match', cmd, os.path.join(run_dir, 'log.txt'), lambda: load_run(run_id))


def start_explain(req):
    """req: run, grain, params, propellant, evals."""
    run_id, grain = req['run'], req['grain']
    found = find_explanation(run_id, grain, req.get('params'))
    if found:
        return {'result': load_explanation(found)}
    if req.get('check_only'):
        return {'none': True}
    run_dir = os.path.join(RUNS_DIR, run_id)
    out = os.path.join(run_dir, 'explain_designs', slug(grain) + ('_built' if req.get('built') else ''))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'design.json'), 'w') as f:
        json.dump(req['params'], f)
    results = next(os.path.join(run_dir, n) for n in sorted(os.listdir(run_dir))
                   if n.startswith('results') and n.endswith('.json')
                   and (not req.get('propellant') or req['propellant'] in n or n == 'results.json'))
    cmd = [sys.executable, '-u', os.path.join(ROOT, 'design_agent', 'explain.py'),
           '--results-json', results, '--pick', grain,
           '--target-csv', os.path.join(run_dir, 'target.csv'),
           '--evals', str(int(req.get('evals', 30))),
           '--workers', str(workers(4)), '--out-dir', out]
    if req.get('propellant'):
        cmd += ['--propellant', req['propellant']]
    return {'job': start_job('explain', cmd, os.path.join(out, 'log.txt'),
                             lambda: load_explanation(out))}


def start_diagnose(req):
    """req: params, label, propellant, use_pressure, and either synthetic
    {fault, value, seed} or csv (text with time, thrust[, pressure])."""
    out = os.path.join(RUNS_DIR, 'diagnose-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    os.makedirs(out, exist_ok=True)
    params, prop = req['params'], req.get('propellant')
    with open(os.path.join(out, 'design.json'), 'w') as f:
        json.dump(params, f)
    injected = None
    if req.get('synthetic'):
        s = req['synthetic']
        meas, injected = synthetic_firing(params, s.get('fault'), s.get('value', 0), s.get('seed', 1), prop)
        rows = zip(meas['time'], meas['thrust'], meas['pressure'])
        label = f"synthetic, {s.get('fault') or 'no fault'}"
    else:
        reader = csv.DictReader(req['csv'].splitlines())
        rows = []
        for r in reader:
            r = {k.strip().lower().split('(')[0].strip(): v for k, v in r.items()}
            rows.append((float(r['time']), float(r['thrust']),
                         float(r['pressure']) if r.get('pressure') not in (None, '') else None))
        if rows and rows[0][2] is not None and max(x[2] for x in rows) < 1000:
            rows = [(a, b, c * 1e6) for a, b, c in rows]  # pressure given in MPa
        label = req.get('csv_name', 'uploaded firing')
    rows = list(rows)
    use_p = req.get('use_pressure', True) and rows and rows[0][2] is not None
    with open(os.path.join(out, 'firing.csv'), 'w') as f:
        f.write('time,thrust' + (',pressure' if use_p else '') + '\n')
        for a, b, c in rows:
            f.write(f'{a:.5f},{b:.4f}' + (f',{c:.1f}' if use_p else '') + '\n')
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump({'label': f"{req.get('label', '')}, {label}{'' if use_p else ', thrust only'}",
                   'design': req.get('label', ''), 'injected': injected}, f, default=float)
    cmd = [sys.executable, '-u', os.path.join(ROOT, 'diagnostic_agent', 'diagnose.py'),
           '--params-json', os.path.join(out, 'design.json'),
           '--measured-csv', os.path.join(out, 'firing.csv'),
           '--workers', str(workers(4)), '--out-dir', out]
    return {'job': start_job('diagnose', cmd, os.path.join(out, 'log.txt'),
                             lambda: load_diagnosis(out),
                             env={'SRM_PROPELLANT': prop} if prop else None)}
