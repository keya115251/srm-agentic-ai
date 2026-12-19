"""
Match a curve: the interface to design_agent/match_curve.py.

Pick a target (a thrust curve CSV, a bundled curve, or a motor class),
set the search, run it, and compare the best design per grain type and per
mixed grain stack against the target. The matcher runs as its own process,
exactly as on the command line, and every run is kept under ui/runs/ so
earlier results can be opened again. Each design can be sent on to the
Explain and Diagnose pages.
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

from common import (COLOURS, INK, ORANGE, PLOT_CONFIG, ROOT, RUNS_DIR, UI_DIR, base_layout,
                    figures)
import targets  # noqa: E402
from simulator_bridge.motor_class import class_of  # noqa: E402
from simulator_bridge.propellants import DEFAULT as DEFAULT_PROPELLANT, propellants  # noqa: E402
from simulator_bridge.stack_motor import SEGMENT_TYPES  # noqa: E402
from structural_tools.casing import DEFAULT_CASE, REFERENCE_GRAIN_DIAMETER  # noqa: E402

GRAINS = ['BATES', 'Finocyl', 'Hybrid', 'Star']
# Every two-segment mix; an end burner can only be the head-end segment.
TWO_SEGMENT_LAYOUTS = [f'{a}-{b}' for a in SEGMENT_TYPES for b in SEGMENT_TYPES
                       if a != b and b != 'EndBurner']


# ---------- helpers ----------

def library_status() -> str:
    """One line per grain: how many library curves exist and their propellant."""
    from simulator_bridge.provenance import current_propellant, sweep_propellant
    raw = os.path.join(ROOT, 'data', 'raw')
    lines = []
    for g in GRAINS:
        csv_path = os.path.join(raw, f'{g.lower()}_sweep_lhs.csv')
        if not os.path.exists(csv_path):
            lines.append(f'{g}: no library here (designs come from the whole-curve model)')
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
    """settings, target, {propellant label: results}, log. With several
    propellants the matcher writes results_<propellant>.json per finalist."""
    d = os.path.join(RUNS_DIR, run_id)
    with open(os.path.join(d, 'settings.json')) as f:
        settings = json.load(f)
    target = targets.read_curve(os.path.join(d, 'target.csv'))
    results = {}
    for name in sorted(os.listdir(d)):
        if name.startswith('results') and name.endswith('.json'):
            with open(os.path.join(d, name)) as f:
                res = json.load(f)
            prop = next((r.get('propellant') for r in res if r.get('propellant')), None)
            results[prop or name[8:-5] or DEFAULT_PROPELLANT] = res
    log = ''
    if os.path.exists(os.path.join(d, 'log.txt')):
        with open(os.path.join(d, 'log.txt'), errors='replace') as f:
            log = f.read()
    return settings, target, results, log


def best_per_design(results, buildable=True):
    """The best eligible design per grain type and stack. buildable=True
    prefers the buildable-size version where the matcher made one (its
    final pick), else the ideal sizes."""
    picks, built = {}, {}
    for r in results:
        if 'match' not in r or r.get('penalty', 0) > 0:
            continue
        pool = built if r['stage'] == 'buildable' else picks
        cur = pool.get(r['grain'])
        if cur is None or r['match']['match_error'] < cur['match']['match_error']:
            pool[r['grain']] = r
    if buildable:
        picks.update(built)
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


def source_label(src: str) -> str:
    if src.startswith('curve-model'):
        return 'whole-curve model'
    if src.startswith('library'):
        return 'library'
    return src.split('#')[0]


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
            'Sizes': 'buildable' if r['stage'] == 'buildable' else 'ideal',
            'Found by': source_label(r.get('source', '')),
        })
    return pd.DataFrame(rows)


def thrust_figure(target, picks, highlight=None, bands=None):
    fig = go.Figure()
    if bands is not None:
        fig.add_trace(go.Scatter(x=bands['time'], y=bands['thrust_p95'], line=dict(width=0),
                                 showlegend=False, hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=bands['time'], y=bands['thrust_p5'], line=dict(width=0),
                                 fill='tonexty', fillcolor='rgba(46,71,86,0.16)',
                                 name=f"90% band, {bands['n']} builds", hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=target['time'], y=target['thrust'], name='Target',
                             line=dict(color=ORANGE, width=2.6, dash='dash')))
    for i, (name, r) in enumerate(picks.items()):
        dim = highlight is not None and name != highlight
        fig.add_trace(go.Scatter(
            x=r['time'], y=r['thrust'], name=f"{name}  {r['match']['match_error']:.3f}",
            line=dict(color=INK if name == highlight else COLOURS[i % len(COLOURS)],
                      width=1.3 if dim else 2.4),
            opacity=0.3 if dim else 1.0))
    return base_layout(fig, 'Thrust (N)', height=430)


def simulate_design(name, params, propellant=None):
    """Real simulation of one design, in its own process."""
    tmp = os.path.join(RUNS_DIR, '_params.json')
    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(tmp, 'w') as f:
        json.dump(params, f)
    env = dict(os.environ)
    if propellant:
        env['SRM_PROPELLANT'] = propellant
    out = subprocess.run([sys.executable, os.path.join(UI_DIR, 'simulate_design.py'), name, tmp],
                         cwd=ROOT, capture_output=True, text=True, timeout=600, env=env)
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
                              help='Space separated, up to 3 segments; an EndBurner only at the head end')
        layouts += extra.split()
        stack_samples = st.number_input('Designs simulated per layout', 4, 500, 48, step=4)
    whole_curve = st.checkbox('Whole-curve model proposals', value=True,
                              help='Adds the designs the whole-curve surrogate scores best '
                                   '(design_agent/curve_search.py).')

    st.header('Propellant')
    props = list(propellants())
    chosen_props = st.multiselect('Propellant', props, default=[DEFAULT_PROPELLANT],
                                  label_visibility='collapsed',
                                  help='Several: each is screened, the best two get the full '
                                       'search, and the run reports which matches best.')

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

    st.header('Refinement and output')
    refine = st.number_input('Designs refined per type', 0, 5, 1,
                             help='Nelder-Mead on the real simulator from the best library '
                                  'designs. 0 skips it and is much faster.')
    refine_evals = st.number_input('Simulations per refinement', 5, 400, 40, step=5)
    buildable_on = st.checkbox('Buildable sizes', value=True,
                               help='Snap the best designs to catalogue grain diameters, '
                                    'drill-size throats and whole-mm lengths.')
    mc_runs = st.number_input('Error band simulations', 0, 1000, 100, step=20,
                              help='Random burn rate and size variation on the final design. '
                                   '0 skips the band.')
    explain_on = st.checkbox('Explain the final design', value=True,
                             help='Writes the explanation the Explain page shows (about a minute).')
    workers = st.number_input('Worker processes', 1, os.cpu_count() or 2,
                              max(1, (os.cpu_count() or 2) - 2))

    st.header('Libraries')
    st.caption(library_status())


# ---------- target ----------

st.title('Match a thrust curve')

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
            data = os.path.join(ROOT, 'data')
            bundled = sorted(f for f in os.listdir(data) if f.endswith('.csv'))
            bench = os.path.join(data, 'benchmark')
            if os.path.isdir(bench):
                bundled += sorted(f'benchmark/{f}' for f in os.listdir(bench) if f.endswith('.csv'))
            pick = st.selectbox('Curve', bundled)
            if pick:
                target, target_label = targets.read_curve(os.path.join(data, pick)), os.path.basename(pick)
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
        figures([('Impulse', f"{s['impulse']:.0f} Ns"), ('Class', s['class']),
                 ('Burn time', f"{s['burn_time']:.2f} s"), ('Average', f"{s['avg']:.0f} N"),
                 ('Peak', f"{s['peak']:.0f} N")])
        st.plotly_chart(base_layout(go.Figure(go.Scatter(
            x=target['time'], y=target['thrust'], line=dict(color=ORANGE, width=2.5))),
            'Thrust (N)', height=260), use_container_width=True, config=PLOT_CONFIG)

    can_run = target is not None and grains and d_min < d_max and chosen_props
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
               '--mc-runs', str(mc_runs),
               '--propellant', *chosen_props,
               '--grains', *grains]
        if layouts:
            cmd += ['--stack-layouts', *layouts]
        else:
            cmd.append('--no-stacks')
        if not whole_curve:
            cmd += ['--surrogate-samples', '0']
        if not buildable_on:
            cmd.append('--no-buildable')
        if explain_on:
            cmd += ['--explain', os.path.join(run_dir, 'explain')]
        if max_p > 0:
            cmd += ['--max-pressure', str(max_p * 1e6)]
        if not structural:
            cmd.append('--no-structural')
        if motor_class:
            cmd += ['--motor-class', motor_class]
        with open(os.path.join(run_dir, 'settings.json'), 'w') as f:
            json.dump({'target': target_label, 'command': cmd, 'max_pressure_mpa': max_p,
                       'propellants': chosen_props}, f, indent=2)

        st.header('Running')
        st.caption(f'Searching {len(grains)} grain types and {len(layouts)} stack layouts with '
                   f"{', '.join(chosen_props)}. The log is the matcher's own output; the run keeps "
                   'going if you leave this page, and its results appear under Run when it finishes.')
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

settings, target, all_results, log = load_run(view)
st.header(settings['target'])
if not all_results:
    st.write('This run has no results (it failed or is still running).')
    st.code(log[-6000:], language=None)
    st.stop()

if len(all_results) > 1:
    order = sorted(all_results, key=lambda p: min(
        (r['match']['match_error'] for r in all_results[p] if 'match' in r and not r.get('penalty')),
        default=9))
    prop = st.radio('Propellant', order, horizontal=True,
                    format_func=lambda p: f"{p}{'  (best)' if p == order[0] else ''}")
else:
    prop = next(iter(all_results))
results = all_results[prop]

has_built = any(r.get('stage') == 'buildable' for r in results)
sizes = 'buildable'
if has_built:
    sizes = st.radio('Sizes', ['buildable', 'ideal'], horizontal=True,
                     help='Buildable: snapped to catalogue grain diameters, drill-size throats '
                          'and whole-mm lengths, then re-simulated.')
picks = best_per_design(results, buildable=(sizes == 'buildable'))
if not picks:
    st.write('No design passed the checks for any grain type or stack.')
    st.code(log[-6000:], language=None)
    st.stop()

best = next(iter(picks))
bm = picks[best]['match']
figures([('Best match', best), ('Match error', f"{bm['match_error']:.3f}", True),
         ('Thrust nRMSE', f"{bm['nrmse']:.3f}"), ('Impulse', f"{bm['impulse_error']:+.1%}"),
         ('Burn time', f"{bm['burn_time_error']:+.1%}"), ('Propellant', prop)])
st.caption('Error = nRMSE + 0.5 |impulse error| + 0.5 |burn time error|, lower is better.')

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
band = next((x for x in results if x.get('stage') == 'error_bands' and x['grain'] == chosen), None)
show_band = band is not None and sizes == 'buildable'
st.plotly_chart(thrust_figure(target, picks, highlight=chosen, bands=band if show_band else None),
                use_container_width=True, config=PLOT_CONFIG)
if show_band:
    def rng(k, scale=1.0, fmt='.0f'):
        v = band[k]
        return f"{v['p5'] * scale:{fmt}} to {v['p95'] * scale:{fmt}}"
    figures([('Impulse, 90%', f"{rng('impulse')} Ns"), ('Burn time, 90%', f"{rng('burn_time', fmt='.2f')} s"),
             ('Peak thrust, 90%', f"{rng('peak_thrust')} N"),
             ('Peak pressure, 90%', f"{rng('peak_pressure', 1e-6, '.2f')} MPa"),
             ('Match error, 90%', f"{band['match_error']['p5']:.3f} to {band['match_error']['p95']:.3f}"),
             ('Builds over a limit', f"{band['bad_fraction']:.0%}")])
    st.caption(f"Band: {band['n']} simulations of this design with random burn rate and "
               'manufacturing size variation (design_agent/robustness.py, placeholder tolerances '
               'until the mech team measures theirs).')

st.text(fmt_params(r['params']))
st.caption(f"Found by: {source_label(r.get('source', ''))} ({r.get('source', '')}). "
           f"Alerts: {'; '.join(r['alerts']) or 'none'}.")

c1, c2, c3 = st.columns([1, 1, 2])
if c1.button('Explain this design'):
    st.session_state.explain_request = {'run': view, 'design': chosen, 'propellant': prop,
                                        'sizes': sizes}
    st.switch_page('views/explain.py')
if c2.button('Diagnose a firing of it'):
    st.session_state.diagnose_request = {'run': view, 'design': chosen, 'propellant': prop,
                                         'sizes': sizes}
    st.switch_page('views/diagnose.py')

key = f'sim::{view}::{prop}::{sizes}::{chosen}'
if key not in st.session_state:
    if c3.button('Simulate pressure and Kn'):
        with st.spinner('Running the simulator...'):
            try:
                st.session_state[key] = simulate_design(chosen, r['params'], prop)
            except Exception as e:
                st.error(f'Simulation failed: {e}')
        if key in st.session_state:
            st.rerun()
else:
    sim = st.session_state[key]
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Scatter(x=sim['time'], y=np.array(sim['pressure']) / 1e6, name='Pressure',
                               line=dict(color=INK, width=2)))
    limit = settings.get('max_pressure_mpa') or 0
    if limit > 0:
        fig.add_hline(y=limit, line=dict(color=ORANGE, dash='dash', width=1),
                      annotation_text=f'limit {limit:g} MPa')
    c1.plotly_chart(base_layout(fig, 'Chamber pressure (MPa)', height=320),
                    use_container_width=True, config=PLOT_CONFIG)
    c2.plotly_chart(base_layout(go.Figure(go.Scatter(
        x=sim['time'], y=sim['kn'], name='Kn', line=dict(color=COLOURS[0], width=2))),
        'Kn', height=320), use_container_width=True, config=PLOT_CONFIG)

with st.expander('All results, including penalized and pre-refinement designs'):
    st.dataframe(pd.DataFrame([{
        'Design': x['grain'], 'Stage': x['stage'], 'Error': x['match']['match_error'],
        'Penalty': x['penalty'], 'Source': x['source']} for x in results if 'match' in x]),
        hide_index=True, use_container_width=True)
with st.expander('Matcher log'):
    st.code(log, language=None)
st.download_button('Download results JSON', json.dumps(results, default=float),
                   file_name=f'match_{view}.json')
