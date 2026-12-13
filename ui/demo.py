"""
Demo version of the interface, on dummy inputs and outputs (ui/demo_data.py).
Same flow as ui/app.py (target, search, results) but nothing is simulated,
so it runs instantly anywhere. Start it with:

    .venv\\Scripts\\python.exe ui\\run_demo.py
"""
import math
import os
import sys
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st

UI_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, UI_DIR)
sys.path.insert(0, os.path.dirname(UI_DIR))

import demo_data  # noqa: E402
import targets  # noqa: E402

BG = '#05070d'
INK = '#d7e3f4'
DIM = '#6c7a91'
RULE = 'rgba(120, 170, 255, 0.14)'
CYAN = '#6fe3ff'
AMBER = '#ffb454'
LINES = [CYAN, AMBER, '#b48cff', '#7cf2a6', '#ff7a90', '#8fa8c8']
MONO = "'IBM Plex Mono', 'JetBrains Mono', Consolas, monospace"
PLOT_CONFIG = {'displayModeBar': False}

st.set_page_config(page_title='SRM inverse design', layout='wide')
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');
html, body, [data-testid="stAppViewContainer"] {{
  background-color: {BG};
  background-image:
    radial-gradient(1px 1px at 12% 18%, rgba(255,255,255,.55), transparent 60%),
    radial-gradient(1px 1px at 78% 9%, rgba(255,255,255,.45), transparent 60%),
    radial-gradient(1px 1px at 63% 71%, rgba(255,255,255,.35), transparent 60%),
    radial-gradient(1px 1px at 31% 83%, rgba(255,255,255,.4), transparent 60%),
    radial-gradient(1px 1px at 91% 52%, rgba(255,255,255,.3), transparent 60%),
    linear-gradient({RULE} 1px, transparent 1px),
    linear-gradient(90deg, {RULE} 1px, transparent 1px);
  background-size: auto, auto, auto, auto, auto, 48px 48px, 48px 48px;
  font-family: 'IBM Plex Sans', sans-serif;
}}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1180px; padding-top: 2.5rem; }}
h1, h2, h3, p, label, li {{ color: {INK}; }}
.title {{ font-family: {MONO}; font-weight: 300; font-size: 2.1rem; letter-spacing: .32em;
          color: {INK}; margin: 0; }}
.subtitle {{ font-family: {MONO}; color: {DIM}; font-size: .85rem; letter-spacing: .08em;
             margin-top: .35rem; }}
.section {{ font-family: {MONO}; font-size: .78rem; letter-spacing: .28em; color: {CYAN};
            border-top: 1px solid {RULE}; padding-top: .7rem; margin: 2.2rem 0 .8rem 0; }}
.section span {{ color: {DIM}; margin-right: 1.2em; }}
.readout {{ font-family: {MONO}; font-size: .9rem; color: {INK}; line-height: 1.9; }}
.readout b {{ color: {CYAN}; font-weight: 400; }}
.readout i {{ color: {DIM}; font-style: normal; }}
.log {{ font-family: {MONO}; font-size: .8rem; color: {DIM}; white-space: pre; line-height: 1.7; }}
.log b {{ color: {CYAN}; font-weight: 400; }}
table.res {{ width: 100%; border-collapse: collapse; font-family: {MONO}; font-size: .84rem; }}
table.res th {{ color: {DIM}; font-weight: 400; text-align: right; padding: .45rem .6rem;
                border-bottom: 1px solid {RULE}; letter-spacing: .06em; }}
table.res td {{ color: {INK}; text-align: right; padding: .45rem .6rem;
                border-bottom: 1px solid rgba(120,170,255,.06); }}
table.res th:first-child, table.res td:first-child {{ text-align: left; }}
table.res tr.best td {{ color: {CYAN}; }}
div.stButton > button[kind="primary"] {{ color: {BG}; font-family: {MONO}; letter-spacing: .12em; }}
.katex {{ color: {INK}; font-size: 1.05em; }}
.note {{ font-family: {MONO}; color: {DIM}; font-size: .74rem; letter-spacing: .05em; }}
</style>
""", unsafe_allow_html=True)


def section(num, text):
    st.markdown(f'<div class="section"><span>{num:02d}</span>{text.upper()}</div>',
                unsafe_allow_html=True)


def styled(fig, ytitle, height=380, xtitle='t  [s]'):
    axis = dict(showgrid=True, gridcolor='rgba(120,170,255,0.10)', zeroline=False,
                linecolor='rgba(120,170,255,0.35)', tickcolor='rgba(120,170,255,0.35)',
                ticks='outside', tickfont=dict(color=DIM, family=MONO, size=11),
                title_font=dict(color=DIM, family=MONO, size=12))
    fig.update_layout(height=height, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      margin=dict(l=60, r=16, t=10, b=48), font=dict(family=MONO, color=INK),
                      legend=dict(orientation='h', y=-0.2, x=0, font=dict(color=DIM, size=11)),
                      xaxis=dict(axis, title=xtitle), yaxis=dict(axis, title=ytitle),
                      hoverlabel=dict(bgcolor=BG, font_family=MONO))
    return fig


def cross_section(seg_types):
    """End-on drawings of each segment's grain: propellant ring and its port."""
    fig = go.Figure()
    theta = np.linspace(0, 2 * math.pi, 241)
    for k, seg in enumerate(seg_types):
        cx = k * 2.6
        fig.add_trace(go.Scatter(x=cx + np.cos(theta), y=np.sin(theta), mode='lines', fill='toself',
                                 fillcolor='rgba(255,180,84,0.16)', line=dict(color=AMBER, width=1.2),
                                 hoverinfo='skip', showlegend=False))
        g = demo_data.GRAIN_SHAPE[seg]
        if seg == 'BATES':
            px, py = g['core'] * np.cos(theta), g['core'] * np.sin(theta)
        elif seg == 'Star':
            n, ri, ro = g['points'], g['inner'], g['outer']
            a = np.linspace(0, 2 * math.pi, 2 * n + 1)
            r = np.where(np.arange(2 * n + 1) % 2 == 0, ro, ri)
            px, py = r * np.cos(a + math.pi / 2), r * np.sin(a + math.pi / 2)
        else:  # Finocyl: core circle with rectangular fins cut outwards
            n, rc, L, w = g['fins'], g['core'], g['fin_len'], g['fin_w']
            pts = []
            for i in range(n):
                a0 = 2 * math.pi * i / n
                half = math.asin(w / rc)
                arc = np.linspace(a0 + half, a0 + 2 * math.pi / n - half, 20)
                pts += list(zip(rc * np.cos(arc), rc * np.sin(arc)))
                a1 = a0 + 2 * math.pi / n
                ux, uy, vx, vy = math.cos(a1), math.sin(a1), -math.sin(a1), math.cos(a1)
                base = rc * math.cos(half)
                pts += [(base * ux - w * vx, base * uy - w * vy),
                        ((rc + L) * ux - w * vx, (rc + L) * uy - w * vy),
                        ((rc + L) * ux + w * vx, (rc + L) * uy + w * vy),
                        (base * ux + w * vx, base * uy + w * vy)]
            pts.append(pts[0])
            px, py = np.array(pts).T
        fig.add_trace(go.Scatter(x=cx + px, y=py, mode='lines', fill='toself', fillcolor=BG,
                                 line=dict(color=CYAN, width=1.4), hoverinfo='skip',
                                 showlegend=False))
        fig.add_annotation(x=cx, y=-1.32, text=f'{k + 1}  {seg.upper()}', showarrow=False,
                           font=dict(family=MONO, size=11, color=DIM))
    fig.update_layout(height=230, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      margin=dict(l=0, r=0, t=0, b=0),
                      xaxis=dict(visible=False, scaleanchor='y',
                                 range=[-1.3, 2.6 * (len(seg_types) - 1) + 1.3]),
                      yaxis=dict(visible=False, range=[-1.55, 1.15]))
    return fig


# ---------- header ----------

st.markdown('<p class="title">SRM&nbsp;INVERSE&nbsp;DESIGN</p>'
            '<p class="subtitle">target thrust curve &rarr; grain geometry &nbsp;&middot;&nbsp; '
            'demo build, dummy data</p>', unsafe_allow_html=True)

# ---------- 01 target ----------

section(1, 'Target thrust curve')
mode = st.radio('target', ['Demo K-class curve', 'Upload CSV', 'Motor class'], horizontal=True,
                label_visibility='collapsed')
target = None
if mode == 'Demo K-class curve':
    target = demo_data.demo_target()
elif mode == 'Upload CSV':
    up = st.file_uploader('time [s], thrust [N]', type=['csv', 'txt'])
    if up is not None:
        try:
            target = targets.read_curve(up)
        except ValueError as e:
            st.error(str(e))
else:
    c1, c2, c3 = st.columns(3)
    letter = c1.selectbox('class', targets.CLASS_LETTERS, index=5)
    burn = c2.number_input('burn time  [s]', 0.2, 20.0, 2.0, step=0.1)
    shape = c3.selectbox('profile', list(targets.SHAPES))
    target = targets.class_curve(letter, burn, shape)

if target is None:
    st.stop()

s = targets.summary(target)
c1, c2 = st.columns([1, 2.4])
c1.markdown(
    f"<div class='readout'><i>I<sub>t</sub></i>&nbsp;&nbsp;<b>{s['impulse']:.0f}</b> N&middot;s<br>"
    f"<i>class</i>&nbsp;&nbsp;<b>{s['class']}</b><br>"
    f"<i>t<sub>b</sub></i>&nbsp;&nbsp;<b>{s['burn_time']:.2f}</b> s<br>"
    f"<i>F&#772;</i>&nbsp;&nbsp;<b>{s['avg']:.0f}</b> N<br>"
    f"<i>F<sub>max</sub></i>&nbsp;&nbsp;<b>{s['peak']:.0f}</b> N</div>", unsafe_allow_html=True)
c2.plotly_chart(styled(go.Figure(go.Scatter(x=target['time'], y=target['thrust'], name='target',
                                            line=dict(color=INK, width=2))), 'F  [N]', height=240),
                use_container_width=True, config=PLOT_CONFIG)

# ---------- 02 search ----------

section(2, 'Search space')
cols = st.columns(6)
picked = [g for g, c in zip(['BATES', 'Finocyl', 'Hybrid', 'Star'], cols)
          if c.checkbox(g, value=True)]
stacks_on = cols[4].checkbox('Stacks', value=True)
c1, c2, c3 = st.columns(3)
c1.slider('grain diameter  [mm]', 18, 250, (18, 250))
c2.number_input('max chamber pressure  [MPa]', 0.0, 20.0, 7.0, step=0.5)
c3.number_input('refinement evaluations', 0, 400, 40, step=10)

allowed = [d for d in demo_data.DESIGNS
           if (len(d[1]) == 1 and d[0] in picked) or (d[0] == 'Hybrid' and 'Hybrid' in picked)
           or (len(d[1]) > 1 and d[0] != 'Hybrid' and stacks_on)]

if st.button('Run search', type='primary', disabled=not allowed):
    box = st.empty()
    shown = []
    for line in demo_data.LOG_LINES:
        shown.append(line.format(I=s['impulse'], tb=s['burn_time'], cls=s['class']))
        box.markdown('<div class="log">' + '\n'.join(
            f'<b>&gt;</b> {l}' for l in shown) + '</div>', unsafe_allow_html=True)
        time.sleep(0.22)
    names = {d[0] for d in allowed}
    st.session_state.results = [r for r in demo_data.run_demo(target) if r['name'] in names]
    st.session_state.results_for = mode
    st.rerun()

results = st.session_state.get('results')
if not results:
    st.markdown('<p class="note">nothing searched yet</p>', unsafe_allow_html=True)
    st.stop()

# ---------- 03 results ----------

section(3, 'Ranked designs')
st.latex(r'\varepsilon \;=\; \mathrm{nRMSE} \;+\; \tfrac{1}{2}\left|\frac{\Delta I_t}{I_t}\right|'
         r' \;+\; \tfrac{1}{2}\left|\frac{\Delta t_b}{t_b}\right|, \qquad'
         r'\mathrm{nRMSE} = \frac{1}{\bar F}\sqrt{\frac{1}{T}\int_0^{T}\!\left(F-F^{*}\right)^2 dt}')

rows = ''.join(
    f"<tr class='{'best' if i == 0 else ''}'><td>{r['name']}</td>"
    f"<td>{r['match']['match_error']:.3f}</td><td>{r['match']['nrmse']:.3f}</td>"
    f"<td>{r['match']['impulse_error']:+.1%}</td><td>{r['match']['burn_time_error']:+.1%}</td>"
    f"<td>{r['match']['impulse']:.0f}</td><td>{r['peak_pressure_mpa']:.2f}</td>"
    f"<td>{r['diameter_mm']:.1f}</td><td>{r['margin']:+.2f}</td></tr>"
    for i, r in enumerate(results))
st.markdown(
    "<table class='res'><tr><th>design</th><th>&epsilon;</th><th>nRMSE</th><th>&Delta;I/I</th>"
    "<th>&Delta;t<sub>b</sub>/t<sub>b</sub></th><th>I<sub>t</sub> [N&middot;s]</th>"
    "<th>P<sub>max</sub> [MPa]</th><th>D [mm]</th><th>margin</th></tr>" + rows + "</table>",
    unsafe_allow_html=True)

fig = go.Figure(go.Scatter(x=target['time'], y=target['thrust'], name='target',
                           line=dict(color=INK, width=2.6)))
for i, r in enumerate(results):
    fig.add_trace(go.Scatter(x=r['time'], y=r['thrust'], name=f"{r['name']}  {r['match']['match_error']:.3f}",
                             line=dict(color=LINES[i % len(LINES)], width=1.6),
                             opacity=1.0 if i == 0 else 0.55))
st.plotly_chart(styled(fig, 'F  [N]', height=420), use_container_width=True, config=PLOT_CONFIG)

# ---------- 04 design ----------

section(4, 'Design')
chosen = st.selectbox('design', [r['name'] for r in results], label_visibility='collapsed')
r = next(x for x in results if x['name'] == chosen)

c1, c2 = st.columns([1.3, 1])
c1.plotly_chart(cross_section(r['segments']), use_container_width=True, config=PLOT_CONFIG)
seg_text = '<br>'.join(f"<i>L<sub>{k + 1}</sub></i>&nbsp;&nbsp;<b>{L:.1f}</b> mm &nbsp;<i>{t}</i>"
                       for k, (t, L) in enumerate(zip(r['segments'], r['segment_lengths_mm'])))
c2.markdown(
    f"<div class='readout'><i>D</i>&nbsp;&nbsp;<b>{r['diameter_mm']:.1f}</b> mm<br>"
    f"<i>D<sub>t</sub></i>&nbsp;&nbsp;<b>{r['throat_mm']:.1f}</b> mm<br>{seg_text}<br>"
    f"<i>&epsilon;</i>&nbsp;&nbsp;<b>{r['match']['match_error']:.3f}</b> &nbsp;"
    f"<i>cos sim</i>&nbsp;&nbsp;<b>{r['match']['cosine_similarity']:.4f}</b></div>",
    unsafe_allow_html=True)

c1, c2 = st.columns(2)
c1.plotly_chart(styled(go.Figure(go.Scatter(x=r['time'], y=r['pressure'], name='Pc',
                                            line=dict(color=AMBER, width=1.8))),
                       'P<sub>c</sub>  [MPa]', height=280), use_container_width=True, config=PLOT_CONFIG)
c2.plotly_chart(styled(go.Figure(go.Scatter(x=r['time'], y=r['kn'], name='Kn',
                                            line=dict(color='#b48cff', width=1.8))),
                       'K<sub>n</sub>  [-]', height=280), use_container_width=True, config=PLOT_CONFIG)

c1, c2, c3 = st.columns(3)
c1.latex(r'\dot r = a\,P_c^{\,n}')
c2.latex(r'K_n = \frac{A_b}{A_t}')
c3.latex(r'F = C_F\,P_c\,A_t')
st.markdown('<p class="note">demo build: designs and curves are dummy data, scored with the '
            'real matching function</p>', unsafe_allow_html=True)
