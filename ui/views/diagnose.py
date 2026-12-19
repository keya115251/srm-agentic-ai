"""
Diagnose: a firing's measured thrust (and pressure) against the design.
Runs diagnostic_agent/diagnose.py, which fits a burn rate offset and each
modelled fault on the simulator, then shows the ranked hypotheses, the
fits over the measurement and the cited causes, checks and fixes from the
failure-mode knowledge base (diagnostic_agent/advise.py).

Until the first static fire, the page can make a synthetic firing of any
design with a chosen fault, sensor lag, noise and build variation.
"""
import glob
import importlib.util
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (COLOURS, GREY, INK, ORANGE, ROOT, RUNS_DIR, SLATE, base_layout, designs_of,
                    figures, list_runs, load_results, read_curve_csv, run_label, run_logged, show)

EXAMPLE_DIR = os.path.join(ROOT, 'docs', 'diagnostic', 'example')
SYNTHETIC = {
    'none (a healthy motor)': None,
    'throat eroding during the burn': ('throat_erosion', 'Erosion rate (1e-11 m/s/Pa)', 0.0, 20.0, 8.0, 1e-11),
    'throat diameter not as designed': ('throat_scale', 'Throat diameter scale', 0.85, 1.15, 1.06, 1.0),
    'nozzle losing thrust': ('nozzle_efficiency', 'Nozzle efficiency', 0.75, 1.0, 0.88, 1.0),
    'core diameter not as designed': ('core_scale', 'Core diameter scale', 0.85, 1.15, 1.05, 1.0),
    'erosive burning': ('erosive', 'Erosive burning strength k', 0.0, 2.0, 1.0, 1.0),
    'an inhibited end burning': ('inhibitor_failure', None, None, None, None, None),
}


def benchmark_module():
    spec = importlib.util.spec_from_file_location(
        'diagnostic_benchmark', os.path.join(ROOT, 'scripts', 'diagnostic_benchmark.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@st.cache_data(show_spinner=False)
def predicted(params_json, propellant):
    from diagnostic_agent.faults import simulate_faulted
    from simulator_bridge.propellants import set_propellant
    if propellant:
        set_propellant(propellant)
    sim = simulate_faulted(json.loads(params_json), {})
    return {k: list(map(float, sim[k])) for k in ('time', 'thrust', 'pressure')}


def make_synthetic(params, fault_key, value, seed, burn_rate_sd, lag, noise, propellant):
    from design_agent.robustness import Tolerances
    from simulator_bridge.propellants import set_propellant
    if propellant:
        set_propellant(propellant)
    mod = benchmark_module()
    rng = np.random.default_rng(seed)
    fault = {} if fault_key is None else {fault_key: value}
    tol = Tolerances(burn_rate_sd=burn_rate_sd)
    meas, faults = mod.fake_firing(params, fault, rng, tol=tol, lag=lag, noise=noise)
    return pd.DataFrame({'time': meas['time'], 'thrust': meas['thrust'],
                         'pressure': meas['pressure']}), faults


def shifted_prediction(pred, firing):
    """The design's predicted curve moved onto the firing's clock."""
    from diagnostic_agent.diagnose import ignition_time
    shift = ignition_time(np.asarray(firing['time']), np.asarray(firing['thrust'])) - \
        ignition_time(np.asarray(pred['time']), np.asarray(pred['thrust']))
    return np.asarray(pred['time']) + shift


def firing_figures(firing, pred, key, unit, scale):
    fig = go.Figure()
    if pred is not None:
        fig.add_trace(go.Scatter(x=shifted_prediction(pred, firing), y=np.asarray(pred[key]) * scale,
                                 name='Design prediction', line=dict(color=GREY, width=1.6, dash='dash')))
    fig.add_trace(go.Scatter(x=firing['time'], y=np.asarray(firing[key]) * scale, name='Firing',
                             line=dict(color=ORANGE, width=1.6)))
    return base_layout(fig, unit, height=300)


def previous_diagnoses():
    out = {}
    for d in sorted(glob.glob(os.path.join(RUNS_DIR, 'diagnose-*')), reverse=True):
        if os.path.exists(os.path.join(d, 'diagnosis.json')):
            when = datetime.strptime(os.path.basename(d)[9:], '%Y%m%d-%H%M%S')
            label = ''
            if os.path.exists(os.path.join(d, 'meta.json')):
                with open(os.path.join(d, 'meta.json')) as f:
                    label = json.load(f).get('label', '')
            out[f"{when:%d %b %H:%M}  {label}"] = d
    if os.path.exists(os.path.join(EXAMPLE_DIR, 'diagnosis.json')):
        out['Docs example: L851 BATES with an eroding throat'] = EXAMPLE_DIR
    return out


# ---------- results ----------

def short(name):
    """'burn rate + nozzle losing thrust (efficiency below design)' -> 'nozzle losing thrust'."""
    if name == 'nominal':
        return 'as designed'
    return name.replace('burn rate + ', '+ ').split(' (')[0]


def hypothesis_figure(diag):
    ranked = list(reversed(diag['ranked']))
    best = diag['ranked'][0]['name']
    colours = [ORANGE if h['name'] == best else (SLATE if h.get('supported') else '#B8C0C6')
               for h in ranked]
    fig = go.Figure(go.Bar(
        y=[short(h['name']) for h in ranked], x=[h['misfit']['total'] * 100 for h in ranked],
        orientation='h', marker_color=colours,
        text=[f"{h['misfit']['total']:.1%}" for h in ranked], textposition='outside',
        cliponaxis=False, hoverinfo='skip'))
    base = diag['baseline'] * 100
    fig.add_vline(x=base, line=dict(color=INK, width=1, dash='dot'),
                  annotation_text='burn rate only', annotation_position='top')
    fig.add_vline(x=base * 0.75, line=dict(color=GREY, width=1, dash='dot'),
                  annotation_text='support bar (25% better)', annotation_position='bottom')
    fig.update_layout(template='simple_white', height=60 + 36 * len(ranked),
                      margin=dict(l=10, r=60, t=30, b=40), font=dict(size=12, color=INK),
                      xaxis_title='Misfit, RMS difference as % of the measured average')
    return fig


def fit_figure(curves, diag, key, unit, scale):
    fig = go.Figure()
    m = curves['measured']
    if m.get(key) is None:
        return None
    hyps = {h['name']: h for h in curves['hypotheses']}
    order = ['nominal'] + [h['name'] for h in diag['ranked'][:3] if h['name'] != 'nominal']
    styles = {0: dict(color=GREY, width=1.4, dash='dash')}
    for i, name in enumerate(order):
        h = hyps.get(name)
        if h is None or h.get(key) is None:
            continue
        style = styles.get(i, dict(color=INK if i == 1 else COLOURS[i - 2], width=2.2 if i == 1 else 1.4))
        label = short(name)
        fig.add_trace(go.Scatter(x=h['time'], y=np.asarray(h[key]) * scale, name=label, line=style))
    fig.add_trace(go.Scatter(x=m['time'], y=np.asarray(m[key]) * scale, name='measured',
                             mode='markers', marker=dict(color=ORANGE, size=3)))
    return base_layout(fig, unit, height=360)


def render_advice(adv):
    if not adv['items']:
        st.write('No failure mode to suggest: the firing is consistent with the design and a '
                 'propellant burn rate close to the model.')
        return
    ref = {s: i + 1 for i, s in enumerate(adv['sources'])}

    def cite(x):
        return ' ' + ''.join(f"[{ref[s]}]" for s in x['src'])
    for it in adv['items']:
        e = it['entry']
        tag = '' if e.get('modelled', True) else '  (not simulated; suggested from what is left over)'
        st.markdown(f"**{e['title']}**{tag}")
        st.markdown(f"<div class='note'>Why it is here: {it['why']}. Signature: {e['signature']}</div>",
                    unsafe_allow_html=True)
        cols = st.columns(3)
        for col, (k, head) in zip(cols, (('causes', 'Possible causes'), ('checks', 'Check after the firing'),
                                          ('fixes', 'Fixes'))):
            col.markdown(f"*{head}*")
            col.markdown('\n'.join(f"- {x['text']}{cite(x)}" for x in e.get(k, [])) or '-')
    with st.expander(f"References ({len(ref)})"):
        lines = []
        for s, n in ref.items():
            src = adv['sources'][s]
            bits = [src.get('author'), src['title'], src.get('where'), str(src.get('year', '') or '')]
            line = f"[{n}] " + ', '.join(b for b in bits if b)
            if src.get('url'):
                line += f" ({src['url']})"
            lines.append(line)
        st.markdown('  \n'.join(lines))


def render(folder):
    from diagnostic_agent.diagnose import describe_faults
    with open(os.path.join(folder, 'diagnosis.json')) as f:
        diag = json.load(f)
    meta = {}
    if os.path.exists(os.path.join(folder, 'meta.json')):
        with open(os.path.join(folder, 'meta.json')) as f:
            meta = json.load(f)
    best = diag['ranked'][0]
    verdict = diag['verdict']
    headline = {'ambiguous': 'Ambiguous', 'burn rate offset only': 'Burn rate offset only'}.get(
        verdict, best['name'].replace('burn rate + ', '').capitalize())
    st.header(f"Diagnosis: {headline}")
    br = best['faults'].get('burn_rate')
    figures([('Best fit', describe_faults(best['faults'])),
             ('Misfit', f"{best['misfit']['total']:.1%}", True),
             ('Burn rate only', f"{diag['baseline']:.1%}"),
             ('As designed', f"{diag['nominal']:.1%}" if diag.get('nominal') is not None else '-'),
             ('Pressure used', 'yes' if diag['has_pressure'] else 'no, thrust only')])
    if meta.get('injected') is not None:
        st.markdown(f"Synthetic firing. Injected: **{describe_faults(meta['injected'])}**. "
                    f"Found: **{describe_faults(best['faults'])}**.")
    st.markdown('\n'.join(f'- {l}' for l in diag['text']))

    curves_path = os.path.join(folder, 'curves.json')
    if os.path.exists(curves_path):
        with open(curves_path) as f:
            curves = json.load(f)
        st.subheader('Fits over the measurement')
        figs = [fit_figure(curves, diag, 'thrust', 'Thrust (N)', 1.0),
                fit_figure(curves, diag, 'pressure', 'Chamber pressure (MPa)', 1e-6)]
        figs = [f for f in figs if f is not None]
        for col, fig in zip(st.columns(len(figs)), figs):
            show(fig, col)
    elif os.path.exists(os.path.join(folder, 'diagnosis.png')):
        st.image(os.path.join(folder, 'diagnosis.png'))

    st.subheader('Every hypothesis tried')
    st.caption('Each fault is fitted together with its own burn rate scale. The bar is the misfit '
               'left after the fit; "+" means burn rate plus that fault.')
    c1, c2 = st.container(), st.container()
    show(hypothesis_figure(diag), c1)
    rows = [{'Hypothesis': h['name'], 'Fitted': describe_faults(h['faults']),
             'Thrust': h['misfit']['thrust'] * 100,
             'Pressure': (h['misfit']['pressure'] * 100 if h['misfit'].get('pressure') is not None
                          else float('nan')),
             'Better than burn rate only': h['gain_vs_burn_rate'] * 100,
             'Supported': 'yes' if h.get('supported') else ''} for h in diag['ranked']]
    c2.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={'Thrust': st.column_config.NumberColumn('Thrust misfit', format='%.1f%%'),
                                'Pressure': st.column_config.NumberColumn('Pressure misfit', format='%.1f%%'),
                                'Better than burn rate only': st.column_config.NumberColumn(format='%+.0f%%')})
    c2.caption('A fault counts as supported when it cuts the burn-rate-only misfit by 25% or '
               'more; faults within 15% of the best misfit cannot be told apart.')

    st.subheader('What could cause it, what to check, how to fix it')
    adv_path = os.path.join(folder, 'advice.json')
    if os.path.exists(adv_path):
        with open(adv_path) as f:
            render_advice(json.load(f))
    else:
        with open(os.path.join(folder, 'report.md')) as f:
            st.markdown(f.read().split('how to fix it', 1)[-1])
    st.caption(f'Folder: {os.path.relpath(folder, ROOT)}. Knowledge base: '
               'diagnostic_agent/knowledge/failure_modes.yaml (every line cited).')


# ---------- page ----------

st.title('Diagnose a firing')
request = st.session_state.pop('diagnose_request', None)

tab_new, tab_old = st.tabs(['New diagnosis', 'Previous diagnoses'])

with tab_old:
    prev = previous_diagnoses()
    if prev:
        pick = st.selectbox('Diagnosis', list(prev), key='dg_prev')
        if st.button('Open', key='dg_open'):
            st.session_state.dg_show = prev[pick]
            st.rerun()
    else:
        st.write('None yet.')

with tab_new:
    st.markdown('**1  The design that was fired**')
    design_sources = ['From a matcher run', 'Benchmark design', 'Upload design JSON']
    if request:
        st.session_state.dg_design_src = design_sources[0]
        st.session_state.dg_run = request['run']
    src = st.radio('Design', design_sources, horizontal=True, key='dg_design_src',
                   label_visibility='collapsed')
    params, design_label, propellant = None, '', None
    if src == 'From a matcher run':
        runs = [r for r in list_runs() if load_results(r)]
        if runs:
            if st.session_state.get('dg_run') not in runs:
                st.session_state.dg_run = runs[0]
            c1, c2 = st.columns(2)
            run_id = c1.selectbox('Run', runs, key='dg_run', format_func=run_label)
            designs = designs_of(load_results(run_id))
            names = list(designs)
            idx = names.index(request['design']) if request and request['design'] in names else 0
            name = c2.selectbox('Design', names, index=idx)
            params, design_label = designs[name]['params'], name
            propellant = designs[name].get('propellant')
        else:
            st.write('No matcher runs with results yet.')
    elif src == 'Benchmark design':
        designs = benchmark_module().DESIGNS
        name = st.selectbox('Design', list(designs))
        params, design_label = designs[name], name
    else:
        up = st.file_uploader('Design JSON', type=['json'], key='dg_up_design')
        if up is not None:
            params, design_label = json.load(up), up.name

    if params is not None:
        st.markdown('**2  The firing**')
        firing_src = st.radio('Firing', ['Synthetic firing of this design', 'Upload a stand CSV',
                                         'Docs example firing'],
                              horizontal=True, key='dg_firing_src', label_visibility='collapsed')
        firing, injected, firing_label = None, None, ''
        if firing_src == 'Upload a stand CSV':
            up = st.file_uploader('CSV with time (s), thrust (N) and optionally pressure (Pa or MPa)',
                                  type=['csv', 'txt'], key='dg_up_firing')
            if up is not None:
                firing = read_curve_csv(up)
                if 'pressure' in firing and firing['pressure'].max() < 1000:
                    firing['pressure'] = firing['pressure'] * 1e6  # given in MPa
                firing_label = up.name
        elif firing_src == 'Docs example firing':
            st.caption('Made for the L851 BATES benchmark design; pick that design above.')
            firing = read_curve_csv(os.path.join(EXAMPLE_DIR, 'firing.csv'))
            firing_label = 'docs example firing'
        else:
            c1, c2 = st.columns([1, 1])
            fault_name = c1.selectbox('Fault to inject', list(SYNTHETIC), index=3)
            spec = SYNTHETIC[fault_name]
            value = None
            if spec and spec[0] == 'inhibitor_failure':
                from diagnostic_agent.faults import inhibited_segments
                segs = inhibited_segments(params)
                if segs:
                    value = c2.selectbox('Segment', segs, format_func=lambda j: f'segment {j + 1}')
                else:
                    c2.write('This design has no inhibited ends.')
            elif spec:
                _, label, lo, hi, default, unit = spec
                value = c2.slider(label, lo, hi, default) * unit
            with st.expander('Build and sensor variation'):
                c1, c2, c3, c4 = st.columns(4)
                br_sd = c1.number_input('Burn rate spread (sd, %)', 0.0, 10.0, 3.0, step=0.5) / 100
                lag = c2.number_input('Sensor lag (ms)', 0.0, 100.0, 15.0, step=5.0) / 1000
                noise = c3.number_input('Noise (% of peak)', 0.0, 10.0, 1.0, step=0.5) / 100
                seed = c4.number_input('Seed', 0, 9999, 1)
            fault_key = spec[0] if spec else None
            ok = fault_key != 'inhibitor_failure' or value is not None
            if ok:
                with st.spinner('Simulating the firing...'):
                    firing, injected = make_synthetic(params, fault_key, value, int(seed), br_sd,
                                                      lag, noise, propellant)
                firing_label = f"synthetic, {fault_name}"

        if firing is not None:
            pred = predicted(json.dumps(params), propellant)
            has_p = 'pressure' in firing and firing['pressure'].notna().all()
            cols = st.columns(2 if has_p else 1)
            show(firing_figures(firing, pred, 'thrust', 'Thrust (N)', 1.0), cols[0])
            if has_p:
                show(firing_figures(firing, pred, 'pressure', 'Chamber pressure (MPa)', 1e-6), cols[1])
            if injected is not None:
                from diagnostic_agent.diagnose import describe_faults
                st.caption(f"Injected: {describe_faults(injected)} (the burn rate offset is the "
                           'random build variation). The diagnosis is not told this.')

            st.markdown('**3  Diagnose**')
            c1, c2, _ = st.columns([1, 1, 2])
            use_p = c1.checkbox('Use the pressure trace', value=has_p, disabled=not has_p,
                                help='Without pressure the throat size cannot be seen (KNSB n is '
                                     'close to 0), and fewer faults can be told apart.')
            workers = c2.number_input('Worker processes', 1, os.cpu_count() or 2,
                                      max(1, (os.cpu_count() or 2) - 1))
            if st.button('Diagnose this firing', type='primary'):
                out = os.path.join(RUNS_DIR, 'diagnose-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
                os.makedirs(out)
                with open(os.path.join(out, 'design.json'), 'w') as f:
                    json.dump(params, f)
                cols_out = ['time', 'thrust'] + (['pressure'] if use_p else [])
                firing[cols_out].to_csv(os.path.join(out, 'firing.csv'), index=False)
                with open(os.path.join(out, 'meta.json'), 'w') as f:
                    json.dump({'label': f"{design_label}, {firing_label}"
                                        f"{'' if use_p else ', thrust only'}",
                               'design': design_label, 'injected': injected}, f, default=float)
                cmd = [sys.executable, '-u', os.path.join(ROOT, 'diagnostic_agent', 'diagnose.py'),
                       '--params-json', os.path.join(out, 'design.json'),
                       '--measured-csv', os.path.join(out, 'firing.csv'),
                       '--workers', str(workers), '--out-dir', out]
                st.caption('Fitting a burn rate offset and each fault on the simulator, about a '
                           'minute.')
                box = st.empty()
                code = run_logged(cmd, os.path.join(out, 'log.txt'), box, tail=12,
                                  env={'SRM_PROPELLANT': propellant} if propellant else None)
                if code == 0:
                    st.session_state.dg_show = out
                    st.rerun()
                st.error(f'diagnose.py stopped with exit code {code}; see the log above.')

folder = st.session_state.get('dg_show')
if folder and os.path.exists(os.path.join(folder, 'diagnosis.json')):
    render(folder)
