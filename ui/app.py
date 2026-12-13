"""
Local interface for the curve matcher (design_agent/match_curve.py).

Pick a target (a thrust curve CSV, a bundled curve, or a motor class),
set the search, run it, and compare the best design per grain type and per
mixed grain stack against the target. The matcher runs as its own process,
exactly as on the command line, and every run is kept under ui/runs/ so
earlier results can be opened again.

Start it from the repository root:
    streamlit run ui/app.py
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

UI_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(UI_DIR)
RUNS_DIR = os.path.join(UI_DIR, 'runs')
sys.path.insert(0, UI_DIR)
sys.path.insert(0, ROOT)


def _find_openmotor():
    """openMotor's motorlib is not vendored (README): use PYTHONPATH if it
    already has it, else $OPENMOTOR_DIR, else an openMotor clone next to this
    repo. Child processes (the matcher, the simulator) get the same path."""
    try:
        import motorlib  # noqa: F401
        return None
    except ImportError:
        pass
    for d in (os.environ.get('OPENMOTOR_DIR'), os.path.join(os.path.dirname(ROOT), 'openMotor')):
        if d and os.path.isdir(os.path.join(d, 'motorlib')):
            sys.path.insert(0, d)
            os.environ['PYTHONPATH'] = os.pathsep.join(
                [d] + [p for p in [os.environ.get('PYTHONPATH')] if p])
            return d
    return None


_find_openmotor()

import targets  # noqa: E402
from simulator_bridge.motor_class import class_of  # noqa: E402
from simulator_bridge.stack_motor import SEGMENT_TYPES  # noqa: E402
from structural_tools.casing import DEFAULT_CASE, REFERENCE_GRAIN_DIAMETER  # noqa: E402

GRAINS = ['BATES', 'Finocyl', 'Hybrid', 'Star']
TWO_SEGMENT_LAYOUTS = [f'{a}-{b}' for a in SEGMENT_TYPES for b in SEGMENT_TYPES if a != b]
# Muted, distinguishable line colours; the target is always black.
COLOURS = ['#1f5f99', '#c2571a', '#2f8a4c', '#8e3b8f', '#9c7a12', '#3a8fa0', '#b23a48',
           '#5b6b7a', '#6d8f2a', '#a3592f']

# Charts without the floating toolbar; zoom and hover still work.
PLOT_CONFIG = {'displayModeBar': False}

st.set_page_config(page_title='SRM curve matcher', layout='wide')
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1200px;}
  h1 {font-size: 1.6rem; font-weight: 600;}
  h2 {font-size: 1.15rem; font-weight: 600; margin-top: 1.5rem;}
  h3 {font-size: 1rem; font-weight: 600;}
  [data-testid="stSidebar"] h2 {margin-top: 0.5rem;}
</style>
""", unsafe_allow_html=True)


# ---------- helpers ----------

def library_status() -> str:
    """One line per grain: how many library curves exist and their propellant."""
    from simulator_bridge.provenance import current_propellant, sweep_propellant
    raw = os.path.join(ROOT, 'data', 'raw')
    lines = []
    for g in GRAINS:
        csv_path = os.path.join(raw, f'{g.lower()}_sweep_lhs.csv')
        if not os.path.exists(csv_path):
            lines.append(f'{g}: no library yet')
            continue
        with open(os.path.join(raw, f'{g.lower()}_sweep_lhs_curves.jsonl')) as f:
            n = sum(1 for _ in f)
        prop = sweep_propellant(csv_path)
        note = '' if prop == current_propellant() else f', will re-simulate the best few with {current_propellant()}'
        lines.append(f'{g}: {n} curves, {prop}{note}')
    return '  \n'.join(lines)


def list_runs():
    if not os.path.isdir(RUNS_DIR):
        return []
    return sorted((d for d in os.listdir(RUNS_DIR)
                   if os.path.exists(os.path.join(RUNS_DIR, d, 'settings.json'))), reverse=True)


def load_run(run_id):
    d = os.path.join(RUNS_DIR, run_id)
    with open(os.path.join(d, 'settings.json')) as f:
        settings = json.load(f)
    target = targets.read_curve(os.path.join(d, 'target.csv'))
    results = None
    if os.path.exists(os.path.join(d, 'results.json')):
        with open(os.path.join(d, 'results.json')) as f:
            results = json.load(f)
    log = ''
    if os.path.exists(os.path.join(d, 'log.txt')):
        with open(os.path.join(d, 'log.txt'), errors='replace') as f:
            log = f.read()
    return settings, target, results, log


def best_per_design(results):
    """match_curve.py's own pick: the eligible library design, replaced by
    its refinement when that is eligible and better."""
    picks = {}
    for r in results:
        if r['penalty'] > 0:
            continue
        cur = picks.get(r['grain'])
        if cur is None or r['match']['match_error'] < cur['match']['match_error']:
            picks[r['grain']] = r
    return dict(sorted(picks.items(), key=lambda kv: kv[1]['match']['match_error']))


def fmt_params(p: dict) -> str:
    def mm(v):
        return f'{v * 1000:.1f} mm'
    if 'segments' in p:
        segs = []
        for s in p['segments']:
            body = ', '.join(f'{k} {v}' if isinstance(v, int) else f'{k} {mm(v)}'
                             for k, v in s.items() if k != 'type')
            segs.append(f"{s['type']} ({body})")
        head = f"OD {mm(p['diameter'])}, throat {mm(p['throat'])}, exit {mm(p['exit'])}"
        return head + '\n' + '\n'.join(f'  segment {i}: {s}' for i, s in enumerate(segs, 1))
    return ', '.join(f'{k} {v}' if isinstance(v, int) else f'{k} {mm(v)}' for k, v in p.items())


def results_table(picks) -> pd.DataFrame:
    rows = []
    for name, r in picks.items():
        m = r['match']
        rows.append({
            'Design': name,
            'Error': m['match_error'],
            'nRMSE': m['nrmse'],
            'Impulse err': m['impulse_error'] * 100,
            'Burn time err': m['burn_time_error'] * 100,
            'Impulse (Ns)': m['impulse'],
            'Class': class_of(m['impulse']),
            'Burn time (s)': m['burn_time'],
            'Peak pressure (MPa)': r['peak_pressure'] / 1e6,
            'OD (mm)': r['params']['diameter'] * 1000,
            'Stage': r['stage'],
        })
    return pd.DataFrame(rows)


def base_layout(fig, ytitle, height=420):
    fig.update_layout(template='simple_white', height=height,
                      margin=dict(l=60, r=20, t=20, b=50),
                      xaxis_title='Time (s)', yaxis_title=ytitle,
                      legend=dict(orientation='h', y=-0.18, x=0),
                      font=dict(size=13))
    fig.update_xaxes(showgrid=True, gridcolor='#eeeeee')
    fig.update_yaxes(showgrid=True, gridcolor='#eeeeee')
    return fig


def thrust_figure(target, picks, highlight=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=target['time'], y=target['thrust'], name='Target',
                             line=dict(color='black', width=3)))
    for i, (name, r) in enumerate(picks.items()):
        dim = highlight is not None and name != highlight
        fig.add_trace(go.Scatter(
            x=r['time'], y=r['thrust'], name=f"{name}  {r['match']['match_error']:.3f}",
            line=dict(color=COLOURS[i % len(COLOURS)], width=1.5 if dim else 2.2),
            opacity=0.35 if dim else 1.0))
    return base_layout(fig, 'Thrust (N)')


def simulate_design(name, params):
    """Real simulation of one design, in its own process."""
    tmp = os.path.join(RUNS_DIR, '_params.json')
    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(tmp, 'w') as f:
        json.dump(params, f)
    out = subprocess.run([sys.executable, os.path.join(UI_DIR, 'simulate_design.py'), name, tmp],
                         cwd=ROOT, capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip().splitlines()[-1] if out.stderr else 'simulation failed')
    return json.loads(out.stdout.strip().splitlines()[-1])


# ---------- sidebar: search settings ----------

with st.sidebar:
    st.header('Search')
    st.caption('Single grain types')
    cols = st.columns(2)
    grains = [g for i, g in enumerate(GRAINS) if cols[i % 2].checkbox(g, value=True, key=f'g_{g}')]
    use_stacks = st.checkbox('Mixed grain stacks', value=True)
    layouts, stack_samples = [], 0
    if use_stacks:
        st.caption('Stack layouts, head end first')
        cols = st.columns(2)
        layouts = [l for i, l in enumerate(TWO_SEGMENT_LAYOUTS)
                   if cols[i % 2].checkbox(l, value=True, key=f'l_{l}')]
        extra = st.text_input('Longer layouts', placeholder='Star-BATES-BATES Finocyl-Star-BATES',
                              help='Space separated, any number of segments')
        layouts += extra.split()
        stack_samples = st.number_input('Designs simulated per layout', 4, 500, 48, step=4)

    st.header('Size and limits')
    c1, c2 = st.columns(2)
    d_min = c1.number_input('Min OD (mm)', 10.0, 300.0, 18.0, step=1.0)
    d_max = c2.number_input('Max OD (mm)', 10.0, 300.0, 250.0, step=1.0)
    max_p = st.number_input('Max chamber pressure (MPa, 0 = none)', 0.0, 30.0, 0.0, step=0.5)
    with st.expander('Case and structure'):
        structural = st.checkbox('Run structural checks', value=True)
        st.caption('Hardware below is for a grain of the reference diameter and is scaled '
                   'with each design. Set the reference to 0 for fixed, real hardware.')
        case_ref = st.number_input('Reference grain OD (mm)', 0.0, 300.0,
                                   round(REFERENCE_GRAIN_DIAMETER * 1e3, 2), step=1.0)
        case_wall = st.number_input('Case wall (mm)', 0.1, 30.0,
                                    DEFAULT_CASE.wall_thickness * 1e3, step=0.1)
        bulkhead = st.number_input('Bulkhead (mm)', 0.5, 60.0,
                                   DEFAULT_CASE.bulkhead_thickness * 1e3, step=0.5)
        n_bolts = st.number_input('Closure bolts', 1, 48, DEFAULT_CASE.n_bolts)
        bolt = st.number_input('Bolt diameter (mm)', 0.5, 30.0,
                               DEFAULT_CASE.bolt_diameter * 1e3, step=0.5)

    st.header('Refinement')
    refine = st.number_input('Designs refined per type', 0, 5, 1,
                             help='Nelder-Mead on the real simulator from the best library '
                                  'designs. 0 skips it and is much faster.')
    refine_evals = st.number_input('Simulations per refinement', 5, 400, 40, step=5)
    workers = st.number_input('Worker processes', 1, os.cpu_count() or 2,
                              max(1, (os.cpu_count() or 2) - 2))

    st.header('Libraries')
    st.caption(library_status())


# ---------- target ----------

st.title('Solid motor curve matcher')

runs = list_runs()
if 'pending_view' in st.session_state:
    st.session_state.view = st.session_state.pop('pending_view')
view = st.selectbox('Run', ['New run'] + runs, key='view',
                    format_func=lambda r: r if r == 'New run' else
                    f"Run of {datetime.strptime(r, '%Y%m%d-%H%M%S'):%d %b, %H:%M:%S}")

if view == 'New run':
    st.header('Target')
    mode = st.radio('Target', ['Upload a thrust curve', 'Bundled curve', 'Motor class'],
                    horizontal=True, label_visibility='collapsed')
    target, target_label, motor_class = None, '', None
    try:
        if mode == 'Upload a thrust curve':
            up = st.file_uploader('CSV with time (s) and thrust (N) columns', type=['csv', 'txt'])
            if up is not None:
                target, target_label = targets.read_curve(up), up.name
        elif mode == 'Bundled curve':
            bundled = sorted(f for f in os.listdir(os.path.join(ROOT, 'data')) if f.endswith('.csv'))
            pick = st.selectbox('Curve', bundled)
            if pick:
                target, target_label = targets.read_curve(os.path.join(ROOT, 'data', pick)), pick
        else:
            c1, c2, c3 = st.columns(3)
            motor_class = c1.selectbox('Class', targets.CLASS_LETTERS, index=5)
            burn = c2.number_input('Burn time (s)', 0.2, 20.0, 2.0, step=0.1)
            shape = c3.selectbox('Shape', list(targets.SHAPES))
            target = targets.class_curve(motor_class, burn, shape)
            target_label = f'{motor_class} class, {burn:g} s, {shape.lower()}'
    except ValueError as e:
        st.error(f'Could not read the curve: {e}')
        target = None

    if target is not None:
        s = targets.summary(target)
        st.write(f"{target_label}: impulse **{s['impulse']:.0f} Ns** (class {s['class']}), "
                 f"burn time **{s['burn_time']:.2f} s**, average **{s['avg']:.0f} N**, "
                 f"peak **{s['peak']:.0f} N**")
        st.plotly_chart(base_layout(go.Figure(go.Scatter(
            x=target['time'], y=target['thrust'], line=dict(color='black', width=2.5))),
            'Thrust (N)', height=260), use_container_width=True, config=PLOT_CONFIG)

    can_run = target is not None and grains and d_min < d_max
    if not grains:
        st.caption('Pick at least one single grain type; the matcher always screens one.')
    if st.button('Run search', type='primary', disabled=not can_run):
        run_id = datetime.now().strftime('%Y%m%d-%H%M%S')
        run_dir = os.path.join(RUNS_DIR, run_id)
        os.makedirs(run_dir)
        target.to_csv(os.path.join(run_dir, 'target.csv'), index=False)
        cmd = [sys.executable, '-u', os.path.join(ROOT, 'design_agent', 'match_curve.py'),
               '--target-csv', os.path.join(run_dir, 'target.csv'),
               '--save-json', os.path.join(run_dir, 'results.json'),
               '--refine', str(refine), '--refine-evals', str(refine_evals),
               '--workers', str(workers),
               '--diameter-mm', str(d_min), str(d_max),
               '--stack-samples', str(stack_samples if layouts else 0),
               '--case-wall-mm', str(case_wall), '--bulkhead-mm', str(bulkhead),
               '--n-bolts', str(n_bolts), '--bolt-mm', str(bolt),
               '--case-reference-mm', str(case_ref),
               '--grains', *grains]
        if layouts:
            cmd += ['--stack-layouts', *layouts]
        if max_p > 0:
            cmd += ['--max-pressure', str(max_p * 1e6)]
        if not structural:
            cmd.append('--no-structural')
        if motor_class:
            cmd += ['--motor-class', motor_class]
        with open(os.path.join(run_dir, 'settings.json'), 'w') as f:
            json.dump({'target': target_label, 'command': cmd, 'max_pressure_mpa': max_p}, f,
                      indent=2)

        st.header('Running')
        st.caption(f'Searching {len(grains)} grain types and {len(layouts)} stack layouts. '
                   'The log is the matcher\'s own output; the run keeps going if you leave '
                   'this page, and its results appear under Run when it finishes.')
        box = st.empty()
        with open(os.path.join(run_dir, 'log.txt'), 'w') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, 'PYTHONUNBUFFERED': '1'})
            while proc.poll() is None:
                time.sleep(0.7)
                with open(os.path.join(run_dir, 'log.txt'), errors='replace') as f:
                    box.code(''.join(f.readlines()[-40:]) or 'starting...', language=None)
        if proc.returncode == 0:
            st.session_state.pending_view = run_id
            st.rerun()
        _, _, _, text = load_run(run_id)
        box.code(text[-6000:], language=None)
        st.error(f'The matcher stopped with exit code {proc.returncode}. See the log above.')
        st.stop()

    st.stop()


# ---------- results of a run ----------

settings, target, results, log = load_run(view)
st.header(settings['target'])
if not results:
    st.write('This run has no results (it failed or is still running).')
    st.code(log[-6000:], language=None)
    st.stop()

picks = best_per_design(results)
if not picks:
    st.write('No design passed the checks for any grain type or stack.')
    st.code(log[-6000:], language=None)
    st.stop()

best = next(iter(picks))
bm = picks[best]['match']
st.write(f"Best match: **{best}**, error {bm['match_error']:.3f} "
         f"(nRMSE {bm['nrmse']:.3f}, impulse {bm['impulse_error']:+.1%}, "
         f"burn time {bm['burn_time_error']:+.1%}). "
         f"Error = nRMSE + 0.5 |impulse error| + 0.5 |burn time error|, lower is better.")

table = results_table(picks)
st.dataframe(
    table, hide_index=True, use_container_width=True,
    column_config={
        'Error': st.column_config.NumberColumn(format='%.3f'),
        'nRMSE': st.column_config.NumberColumn(format='%.3f'),
        'Impulse err': st.column_config.NumberColumn(format='%+.1f%%'),
        'Burn time err': st.column_config.NumberColumn(format='%+.1f%%'),
        'Impulse (Ns)': st.column_config.NumberColumn(format='%.0f'),
        'Burn time (s)': st.column_config.NumberColumn(format='%.2f'),
        'Peak pressure (MPa)': st.column_config.NumberColumn(format='%.2f'),
        'OD (mm)': st.column_config.NumberColumn(format='%.1f'),
    })

st.header('Design')
chosen = st.selectbox('Design', list(picks), label_visibility='collapsed')
r = picks[chosen]
st.plotly_chart(thrust_figure(target, picks, highlight=chosen), use_container_width=True, config=PLOT_CONFIG)

st.text(fmt_params(r['params']))
st.caption(f"Source: {r['source']}. Alerts: {'; '.join(r['alerts']) or 'none'}.")

key = f'sim::{view}::{chosen}'
if key not in st.session_state:
    if st.button('Simulate pressure and Kn for this design'):
        with st.spinner('Running the simulator...'):
            try:
                st.session_state[key] = simulate_design(chosen, r['params'])
            except Exception as e:
                st.error(f'Simulation failed: {e}')
        if key in st.session_state:
            st.rerun()
else:
    sim = st.session_state[key]
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Scatter(x=sim['time'], y=np.array(sim['pressure']) / 1e6, name='Pressure',
                               line=dict(color=COLOURS[0], width=2)))
    limit = settings.get('max_pressure_mpa') or 0
    if limit > 0:
        fig.add_hline(y=limit, line=dict(color='#b23a48', dash='dash', width=1),
                      annotation_text=f'limit {limit:g} MPa')
    c1.plotly_chart(base_layout(fig, 'Chamber pressure (MPa)', height=320),
                    use_container_width=True, config=PLOT_CONFIG)
    c2.plotly_chart(base_layout(go.Figure(go.Scatter(
        x=sim['time'], y=sim['kn'], name='Kn', line=dict(color=COLOURS[1], width=2))),
        'Kn', height=320), use_container_width=True, config=PLOT_CONFIG)

with st.expander('All results, including penalized and pre-refinement designs'):
    st.dataframe(pd.DataFrame([{
        'Design': x['grain'], 'Stage': x['stage'], 'Error': x['match']['match_error'],
        'Penalty': x['penalty'], 'Source': x['source']} for x in results]),
        hide_index=True, use_container_width=True)
with st.expander('Matcher log'):
    st.code(log, language=None)
st.download_button('Download results JSON', json.dumps(results, default=float),
                   file_name=f'match_{view}.json')
