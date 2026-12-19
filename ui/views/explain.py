"""
Explain: why a design's thrust curve has its shape, what drives it, why it
beat the other grain types and what keeps it from matching the target
better. Shows what design_agent/explain.py writes (facts.json, curves.json);
every number on the page comes from openMotor runs of the design or of a
named change to it.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from common import (COLOURS, GREY, INK, ORANGE, PHASE_FILL, ROOT, RUNS_DIR, SLATE, base_layout,
                    designs_of, figures, list_runs, load_results, read_curve_csv, run_label, show,
                    slug, run_logged)

OUTPUTS = [('total_impulse', 'Impulse'), ('peak_thrust', 'Peak thrust'), ('burn_time', 'Burn time'),
           ('avg_thrust', 'Average thrust'), ('peak_pressure', 'Peak pressure')]


# ---------- finding explanations ----------

def saved_explanations():
    """{label: folder} for every facts.json in the docs examples, the
    matcher runs and outputs/."""
    found = {}
    for pattern, tag in ((os.path.join(ROOT, 'docs', 'explain', '*', 'facts.json'), 'example'),
                         (os.path.join(RUNS_DIR, '**', 'facts.json'), 'run'),
                         (os.path.join(ROOT, 'outputs', '**', 'facts.json'), 'outputs')):
        for path in sorted(glob.glob(pattern, recursive=True), key=os.path.getmtime, reverse=True):
            d = os.path.dirname(path)
            try:
                with open(path) as f:
                    name = json.load(f).get('name', '?')
            except (OSError, ValueError):
                continue
            where = os.path.relpath(d, ROOT)
            if tag == 'run':
                run_id = os.path.relpath(d, RUNS_DIR).split(os.sep)[0]
                where = run_label(run_id)
            found[f"{name}  ({tag}: {where})"] = d
    return found


def explanation_for(run_id, design_name, params):
    """An existing explanation of this design in this run, if any."""
    for path in glob.glob(os.path.join(RUNS_DIR, run_id, 'explain*', '**', 'facts.json'),
                          recursive=True) + glob.glob(os.path.join(RUNS_DIR, run_id, 'explain*',
                                                                   'facts.json')):
        try:
            with open(path) as f:
                facts = json.load(f)
        except (OSError, ValueError):
            continue
        if facts.get('name') == design_name and _close(facts.get('design'), params):
            return os.path.dirname(path)
    return None


def _close(a, b):
    try:
        return json.dumps(a, sort_keys=True, default=lambda x: round(x, 6)) == \
            json.dumps(b, sort_keys=True, default=lambda x: round(x, 6)) or \
            np.allclose(_flat(a), _flat(b), rtol=1e-6)
    except Exception:
        return False


def _flat(p):
    if isinstance(p, dict):
        return [v for k in sorted(p) for v in _flat(p[k])]
    if isinstance(p, list):
        return [v for x in p for v in _flat(x)]
    return [float(p)] if isinstance(p, (int, float)) else []


@st.cache_data(show_spinner='Simulating the design...')
def simulate_curves(params_json, propellant):
    """Fallback for explanations saved before curves.json existed."""
    from simulator_bridge.detailed import as_stack, segment_labels, simulate_detailed
    from simulator_bridge.propellants import set_propellant
    if propellant:
        set_propellant(propellant)
    params = json.loads(params_json)
    d = simulate_detailed(params)
    return {'time': list(map(float, d['time'])), 'thrust': list(map(float, d['thrust'])),
            'pressure': list(map(float, d['pressure'])), 'kn': list(map(float, d['kn'])),
            'segments': segment_labels(as_stack(params)),
            'seg_area_cm2': (np.asarray(d['seg_area']) * 1e4).T.tolist()}


def load_explanation(folder):
    with open(os.path.join(folder, 'facts.json')) as f:
        facts = json.load(f)
    path = os.path.join(folder, 'curves.json')
    if os.path.exists(path):
        with open(path) as f:
            curves = json.load(f)
    else:
        curves = simulate_curves(json.dumps(facts['design']), facts['anatomy'].get('propellant'))
    target = None
    if os.path.exists(os.path.join(folder, 'target.csv')):
        target = read_curve_csv(os.path.join(folder, 'target.csv'))
    report = ''
    if os.path.exists(os.path.join(folder, 'report.md')):
        with open(os.path.join(folder, 'report.md')) as f:
            report = f.read()
    return facts, curves, target, report


# ---------- figures ----------

def shape_figure(facts, curves, target):
    fig = go.Figure()
    for p in facts['anatomy']['phases']:
        fig.add_vrect(x0=p['t0'], x1=p['t1'], fillcolor=PHASE_FILL[p['trend']], line_width=0,
                      layer='below', annotation_text=p['trend'], annotation_position='top left',
                      annotation_font=dict(size=11, color=GREY))
    if target is not None:
        fig.add_trace(go.Scatter(x=target['time'], y=target['thrust'], name='Target',
                                 line=dict(color=ORANGE, width=2, dash='dash')))
    fig.add_trace(go.Scatter(x=curves['time'], y=curves['thrust'], name='Design',
                             line=dict(color=INK, width=2.4)))
    top = max(curves['thrust'])
    for i, e in enumerate(facts['anatomy']['events']):
        fig.add_vline(x=e['time'], line=dict(color=SLATE, width=1, dash='dot'))
        fig.add_annotation(x=e['time'], y=top * (1.04 - 0.08 * (i % 3)), text=str(i + 1),
                           showarrow=False, font=dict(size=11, color=SLATE),
                           bgcolor='white')
    return base_layout(fig, 'Thrust (N)', height=360)


def area_figure(curves):
    fig = make_subplots(specs=[[{'secondary_y': True}]])
    for i, (label, area) in enumerate(zip(curves['segments'], curves['seg_area_cm2'])):
        fig.add_trace(go.Scatter(x=curves['time'], y=area, name=label, stackgroup='a',
                                 line=dict(width=0.6, color=COLOURS[i % len(COLOURS)]),
                                 hovertemplate='%{y:.0f} cm²<extra>' + label + '</extra>'),
                      secondary_y=False)
    # Kn is burning area over throat area, so the stack's top is the Kn curve:
    # the right axis is the left one divided by the throat area.
    total = np.sum(np.asarray(curves['seg_area_cm2'], float), axis=0)
    kn = np.asarray(curves['kn'], float)
    ok = kn > 0
    throat_cm2 = float(np.median(total[ok] / kn[ok])) if ok.any() else 1.0
    top = float(total.max()) * 1.08
    fig.add_trace(go.Scatter(x=curves['time'], y=kn, name='Kn', showlegend=False,
                             line=dict(width=0), hovertemplate='Kn %{y:.0f}<extra></extra>'),
                  secondary_y=True)
    base_layout(fig, 'Burning area (cm²)', height=360)
    fig.update_yaxes(range=[0, top], secondary_y=False)
    fig.update_yaxes(title_text='Kn', range=[0, top / throat_cm2], secondary_y=True, showgrid=False)
    return fig


def drivers_frames(drivers):
    rows = drivers['rows']
    elastic = pd.DataFrame([[r['effect'].get(k) if r['effect'].get(k) is not None else np.nan
                             for k, _ in OUTPUTS] for r in rows],
                           index=[r['dim'] for r in rows], columns=[n for _, n in OUTPUTS])
    moves = pd.DataFrame([{
        'dim': r['dim'],
        'down': (r['moves'][0].get('match_error') if r['moves'][0].get('ok') else None),
        'up': (r['moves'][1].get('match_error') if len(r['moves']) > 1 and r['moves'][1].get('ok')
               else None)} for r in rows])
    return elastic, moves


def elasticity_figure(elastic):
    z = elastic.values.astype(float)
    lim = float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 1.0
    text = [[('' if not np.isfinite(v) else f'{v:+.2f}') for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=list(elastic.columns), y=list(elastic.index), text=text, texttemplate='%{text}',
        textfont=dict(size=11), zmin=-lim, zmax=lim, xgap=1, ygap=1,
        colorscale=[[0, SLATE], [0.5, '#FFFFFF'], [1, ORANGE]],
        colorbar=dict(title=dict(text='elasticity', side='right'), thickness=10),
        hovertemplate='%{y} on %{x}: %{z:+.2f}<extra></extra>'))
    fig.update_layout(template='simple_white', height=max(320, 26 * len(elastic) + 90),
                      margin=dict(l=10, r=10, t=10, b=40), font=dict(size=12, color=INK))
    fig.update_yaxes(autorange='reversed')
    fig.update_xaxes(side='bottom')
    return fig


def moves_figure(moves, base_error):
    fig = go.Figure()
    fig.add_vline(x=base_error, line=dict(color=INK, width=1.2),
                  annotation_text=f'now {base_error:.3f}', annotation_position='bottom right')
    for col, name, colour, sym in (('down', '5% smaller', SLATE, 'triangle-left'),
                                   ('up', '5% larger', ORANGE, 'triangle-right')):
        fig.add_trace(go.Scatter(x=moves[col], y=moves['dim'], mode='markers', name=name,
                                 marker=dict(color=colour, size=10, symbol=sym),
                                 hovertemplate='%{y}: %{x:.3f}<extra>' + name + '</extra>'))
    fig.update_layout(template='simple_white', height=max(320, 26 * len(moves) + 90),
                      margin=dict(l=10, r=10, t=24, b=40), font=dict(size=12, color=INK),
                      xaxis_title='Match error after the move',
                      legend=dict(orientation='h', y=1.0, yanchor='bottom', x=0.5, xanchor='center'))
    fig.update_yaxes(autorange='reversed', showgrid=True, gridcolor='#F0F0F0')
    fig.update_xaxes(showgrid=True, gridcolor='#EEEEEE')
    return fig


def terms_figure(ranking):
    names = [r['grain'] for r in ranking]
    fig = go.Figure()
    for key, label, colour in (('nrmse', 'thrust RMS', SLATE), ('impulse', '0.5 |impulse err|', ORANGE),
                               ('burn_time', '0.5 |burn time err|', '#B08A2E')):
        fig.add_trace(go.Bar(y=names, x=[r['terms'][key] for r in ranking], name=label,
                             orientation='h', marker_color=colour,
                             hovertemplate='%{y}: %{x:.3f}<extra>' + label + '</extra>'))
    fig.update_layout(barmode='stack', template='simple_white',
                      height=max(220, 44 * len(names) + 110), margin=dict(l=10, r=10, t=40, b=40),
                      font=dict(size=12, color=INK), xaxis_title='Match error',
                      legend=dict(orientation='h', y=1.0, yanchor='bottom', x=0, traceorder='normal'))
    fig.update_yaxes(autorange='reversed')
    return fig


def window_label(w):
    if w['label'].startswith('after'):
        return f"{w['label']}<br>after {w['t0']:.2f} s"
    return f"{w['label']}<br>{w['t0']:.2f} to {w['t1']:.2f} s"


def windows_figure(ranking):
    fig = go.Figure()
    for i, r in enumerate(ranking):
        labels = [window_label(w) for w in r['windows']]
        fig.add_trace(go.Bar(x=labels, y=[w['rms_diff'] * 100 for w in r['windows']],
                             name=r['grain'], marker_color=INK if i == 0 else COLOURS[(i) % len(COLOURS)],
                             hovertemplate='%{y:.1f}%<extra>' + r['grain'] + '</extra>'))
    fig.update_layout(barmode='group', template='simple_white', height=300,
                      margin=dict(l=60, r=10, t=10, b=60), font=dict(size=12, color=INK),
                      yaxis_title='RMS thrust difference<br>(% of target average)',
                      legend=dict(orientation='h', y=-0.35, x=0))
    return fig


def error_share_figure(windows):
    labels = [window_label(w) for w in windows]
    colours = [SLATE if w['mean_diff'] < 0 else ORANGE for w in windows]
    text = [f"{w['share']:.0%}, {'below' if w['mean_diff'] < 0 else 'above'} by "
            f"{abs(w['mean_diff']):.0%}" for w in windows]
    fig = go.Figure(go.Bar(y=labels, x=[w['share'] * 100 for w in windows], orientation='h',
                           marker_color=colours, text=text, textposition='outside',
                           cliponaxis=False, hoverinfo='skip'))
    fig.update_layout(template='simple_white', height=max(220, 52 * len(windows) + 80),
                      margin=dict(l=10, r=90, t=10, b=40), font=dict(size=12, color=INK),
                      xaxis_title='Share of the squared thrust error (%)')
    fig.update_yaxes(autorange='reversed')
    return fig


def margins_figure(margins):
    labels = [m['limit'] for m in margins]
    vals = [m['margin'] * 100 for m in margins]
    fig = go.Figure(go.Bar(y=labels, x=[min(v, 100) for v in vals], orientation='h',
                           marker_color=[ORANGE if v < 15 else SLATE for v in vals],
                           text=[f"{v:.0f}%: {m['value']:.3g} vs limit {m['limit_value']:.3g}"
                                 f" {m.get('unit') or ''}" for v, m in zip(vals, margins)],
                           textposition='outside', cliponaxis=False, hoverinfo='skip'))
    fig.add_vline(x=15, line=dict(color=GREY, width=1, dash='dot'))
    fig.update_layout(template='simple_white', height=max(200, 52 * len(labels) + 80),
                      margin=dict(l=10, r=210, t=10, b=40), font=dict(size=12, color=INK),
                      xaxis_title='Margin inside the limit (%, bars stop at 100)',
                      xaxis_range=[0, 100])
    fig.update_yaxes(autorange='reversed')
    return fig


def bullets(lines):
    st.markdown('\n'.join(f'- {l}' for l in lines))


# ---------- page ----------

def render(folder):
    facts, curves, target, report = load_explanation(folder)
    s = facts['summary']
    wnb = facts.get('why_not_better')
    st.header(f"Why this design: {facts['name']}")
    items = [('Impulse', f"{s['total_impulse']:.0f} Ns"), ('Peak thrust', f"{s['peak_thrust']:.0f} N"),
             ('Burn time', f"{s['burn_time']:.2f} s"), ('Average thrust', f"{s['avg_thrust']:.0f} N"),
             ('Peak pressure', f"{s['peak_pressure'] / 1e6:.2f} MPa"),
             ('Propellant', facts['anatomy'].get('propellant', ''))]
    if wnb:
        items.append(('Match error', f"{wnb['match']['match_error']:.3f}", True))
    figures(items)
    st.caption('Every statement comes from an openMotor run of this design or of a named change '
               'to it. Nothing here comes from a surrogate or a language model.')

    # 1. shape
    st.subheader('1  Why the curve has its shape')
    c1, c2 = st.columns(2)
    show(shape_figure(facts, curves, target), c1)
    show(area_figure(curves), c2)
    events = facts['anatomy']['events']
    if events:
        st.markdown('  \n'.join(f"**{i + 1}**  {e['time']:.2f} s: {e['text']}"
                                for i, e in enumerate(events)))
    phases = facts['anatomy']['phases']
    texts = facts['anatomy']['text'][1:]
    cols = st.columns(len(phases))
    for col, p, text in zip(cols, phases, texts + [''] * len(phases)):
        col.markdown(f"**{p['t0']:.2f} to {p['t1']:.2f} s, {p['trend']}**")
        rows = [{'Segment': g['label'], 'Port growth': g['perimeter_cm2'],
                 'Length': g['length_cm2'], 'End faces': g['faces_cm2'],
                 'Burnout': g['burnout_cm2']} for g in p['segments']]
        col.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                      column_config={k: st.column_config.NumberColumn(format='%+.0f')
                                     for k in ('Port growth', 'Length', 'End faces', 'Burnout')})
        col.caption('Change in burning area, cm². ' + text.split('. Main changes')[0] + '.')
    with st.expander('Full text of this part'):
        bullets(facts['anatomy']['text'])

    # 2. drivers
    drivers = facts.get('drivers')
    if drivers:
        st.subheader('2  What drives it')
        elastic, moves = drivers_frames(drivers)
        base_err = drivers['base'].get('match_error')
        if base_err is not None and moves[['down', 'up']].notna().any().any():
            c1, c2 = st.columns([3, 2])
            show(elasticity_figure(elastic), c1)
            show(moves_figure(moves, base_err), c2)
        else:
            show(elasticity_figure(elastic))
        st.caption('Left: % change of each output per % change of the dimension (each moved 5% '
                   'either way and re-simulated). Right: the match error after each move.')
        bullets(drivers['text'][1:])

    # 3. why this one
    why = facts.get('why_this')
    if why and why.get('ranking'):
        st.subheader('3  Why this one and not the others')
        c1, c2 = st.columns([2, 3])
        show(terms_figure(why['ranking']), c1)
        show(windows_figure(why['ranking']), c2)
        bullets(why['text'])

    # 4. why not better
    if wnb:
        st.subheader('4  What keeps it from matching better')
        c1, c2 = st.columns(2)
        c1.markdown('**Where the remaining error sits**')
        show(error_share_figure(wnb['windows']), c1)
        if wnb.get('margins'):
            c2.markdown('**Distance to each limit**')
            show(margins_figure(wnb['margins']), c2)
        cf = wnb.get('counterfactuals') or []
        control = next((c['match_error'] for c in cf if c['run'].startswith('control') and c['ok']),
                       None)
        if cf:
            rows = []
            for c in cf:
                gain = (control - c['match_error']) if (control is not None and c['ok']) else None
                binding = (gain is not None and not c['run'].startswith('control')
                           and gain > max(0.005, 0.1 * control))
                rows.append({'Search': c['run'], 'Match error': c['match_error'] if c['ok'] else None,
                             'Better than control by': (gain if not c['run'].startswith('control')
                                                        else float('nan')),
                             'Peak pressure (MPa)': c.get('peak_pressure_mpa'),
                             'Binding': 'yes' if binding else ('' if c['run'].startswith('control') else 'no')})
            st.markdown(f"**Counterfactual searches** ({wnb.get('evals', '')} simulations each, "
                        'Nelder-Mead from this design, each lifting one limit)')
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                         column_config={'Match error': st.column_config.NumberColumn(format='%.3f'),
                                        'Better than control by': st.column_config.NumberColumn(format='%+.3f'),
                                        'Peak pressure (MPa)': st.column_config.NumberColumn(format='%.2f')})
        bullets(wnb['text'])

    with st.expander('Report as written to report.md'):
        st.markdown(report.split('\n', 1)[-1] if report else 'No report.md in this folder.')
    st.caption(f'Folder: {os.path.relpath(folder, ROOT)}')
    st.download_button('Download facts.json', json.dumps(facts, indent=1),
                       file_name=f"explain_{slug(facts['name'])}.json")


st.title('Explain a design')

request = st.session_state.pop('explain_request', None)
sources = ['From a matcher run', 'Saved explanation', 'A design file']
if request:
    st.session_state.ex_source = sources[0]
    st.session_state.ex_run = request['run']
source = st.radio('Source', sources, horizontal=True, key='ex_source', label_visibility='collapsed')

folder = None
if source == 'From a matcher run':
    runs = [r for r in list_runs() if load_results(r)]
    if not runs:
        st.write('No matcher runs with results yet. Run one on the Match a curve page, or open a '
                 'saved explanation.')
        st.stop()
    if st.session_state.get('ex_run') not in runs:
        st.session_state.ex_run = runs[0]
    c1, c2, c3 = st.columns([2, 2, 1])
    run_id = c1.selectbox('Run', runs, key='ex_run', format_func=run_label)
    run_dir = os.path.join(RUNS_DIR, run_id)
    files = sorted(f for f in os.listdir(run_dir) if f.startswith('results') and f.endswith('.json'))
    results_file = files[0]
    if len(files) > 1:
        results_file = c3.selectbox('Results', files, format_func=lambda f: f[8:-5] or 'default')
    with open(os.path.join(run_dir, results_file)) as f:
        results = json.load(f)
    designs = designs_of(results)
    names = list(designs)
    idx = names.index(request['design']) if request and request['design'] in names else 0
    name = c2.selectbox('Design', names, index=idx,
                        format_func=lambda n: f"{n}  ({designs[n]['match']['match_error']:.3f}, "
                                              f"{'buildable' if designs[n]['stage'] == 'buildable' else 'ideal'})")
    design = designs[name]
    folder = explanation_for(run_id, name, design['params'])
    if folder is None:
        st.write(f"{name} has not been explained yet. This runs design_agent/explain.py: one "
                 'detailed simulation, two per dimension for the drivers and four counterfactual '
                 'searches, about a minute on 4 cores.')
        c1, c2, _ = st.columns([1, 1, 3])
        evals = c1.number_input('Simulations per counterfactual search', 10, 200, 30, step=10)
        workers = c2.number_input('Worker processes', 1, os.cpu_count() or 2,
                                  max(1, (os.cpu_count() or 2) - 2))
        if st.button('Explain this design', type='primary'):
            out = os.path.join(run_dir, 'explain_designs', slug(name))
            cmd = [sys.executable, '-u', os.path.join(ROOT, 'design_agent', 'explain.py'),
                   '--results-json', os.path.join(run_dir, results_file), '--pick', name,
                   '--target-csv', os.path.join(run_dir, 'target.csv'),
                   '--evals', str(evals), '--workers', str(workers), '--out-dir', out]
            if design.get('propellant'):
                cmd += ['--propellant', design['propellant']]
            try:
                with open(os.path.join(run_dir, 'settings.json')) as f:
                    mp = json.load(f).get('max_pressure_mpa') or 0
            except (OSError, ValueError):
                mp = 0
            if mp > 0:
                cmd += ['--max-pressure', str(mp * 1e6)]
            box = st.empty()
            code = run_logged(cmd, os.path.join(out, 'log.txt'), box)
            if code == 0:
                st.rerun()
            st.error(f'explain.py stopped with exit code {code}; see the log above.')
        st.stop()

elif source == 'Saved explanation':
    saved = saved_explanations()
    if not saved:
        st.write('No saved explanations found.')
        st.stop()
    label = st.selectbox('Explanation', list(saved))
    folder = saved[label]

else:
    c1, c2 = st.columns(2)
    up = c1.file_uploader('Design JSON (a params dict as the matcher saves it)', type=['json'])
    tgt = c2.file_uploader('Target thrust curve CSV (optional)', type=['csv', 'txt'])
    if up is None:
        st.stop()
    params = json.load(up)
    from datetime import datetime
    out = os.path.join(RUNS_DIR, 'explain-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
    if st.button('Explain this design', type='primary'):
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'design.json'), 'w') as f:
            json.dump(params, f)
        cmd = [sys.executable, '-u', os.path.join(ROOT, 'design_agent', 'explain.py'),
               '--params-json', os.path.join(out, 'design.json'), '--out-dir', out]
        if tgt is not None:
            df = read_curve_csv(tgt)
            df[['time', 'thrust']].to_csv(os.path.join(out, 'target_in.csv'), index=False)
            cmd += ['--target-csv', os.path.join(out, 'target_in.csv')]
        box = st.empty()
        code = run_logged(cmd, os.path.join(out, 'log.txt'), box)
        if code != 0:
            st.error(f'explain.py stopped with exit code {code}; see the log above.')
            st.stop()
        st.session_state.ex_uploaded = out
    folder = st.session_state.get('ex_uploaded')
    if not folder:
        st.stop()

render(folder)
