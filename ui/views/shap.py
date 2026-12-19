"""
Surrogate SHAP: what each surrogate relies on (mean |SHAP| share per input)
next to what really drives the simulator (the swap test), with the rank
agreement between them. Reads surrogate/shap_explain.py's shap.json from
outputs/shap/ if it exists, else the committed docs/explain/shap/.
"""
import json
import os

import plotly.graph_objects as go
import streamlit as st

from common import GREY, INK, ORANGE, ROOT, SLATE, figures, show

OUTPUTS = [('peak_thrust', 'Peak thrust'), ('total_impulse', 'Impulse'),
           ('peak_pressure', 'Peak pressure'), ('peak_kn', 'Peak Kn')]
TRUST = 0.7  # below this rank agreement, the SHAP ranking says little about the physics


def shares(d):
    tot = sum(abs(v) for v in d.values()) or 1.0
    return {k: abs(v) / tot for k, v in d.items()}


def dumbbell(shap_share, sim_share, title):
    inputs = sorted(shap_share, key=lambda k: -max(shap_share[k], sim_share.get(k, 0)))
    fig = go.Figure()
    for k in inputs:
        fig.add_trace(go.Scatter(x=[shap_share[k] * 100, sim_share.get(k, 0) * 100], y=[k, k],
                                 mode='lines', line=dict(color='#D5DADD', width=3),
                                 showlegend=False, hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[shap_share[k] * 100 for k in inputs], y=inputs, mode='markers',
                             name='surrogate (SHAP)', marker=dict(color=SLATE, size=11),
                             hovertemplate='%{y}: %{x:.0f}%<extra>SHAP</extra>'))
    fig.add_trace(go.Scatter(x=[sim_share.get(k, 0) * 100 for k in inputs], y=inputs,
                             mode='markers', name='simulator (swap test)',
                             marker=dict(color=ORANGE, size=11, symbol='diamond'),
                             hovertemplate='%{y}: %{x:.0f}%<extra>simulator</extra>'))
    fig.update_layout(template='simple_white', height=70 + 30 * len(inputs),
                      margin=dict(l=10, r=10, t=36, b=40), font=dict(size=12, color=INK),
                      title=dict(text=title, font=dict(size=13), x=0, y=0.98),
                      xaxis_title='Share of importance (%)', showlegend=False)
    fig.update_yaxes(autorange='reversed', showgrid=True, gridcolor='#F2F2F2')
    fig.update_xaxes(showgrid=True, gridcolor='#EEEEEE', rangemode='tozero')
    return fig


st.title('What the surrogates rely on')

candidates = [os.path.join(ROOT, 'outputs', 'shap', 'shap.json'),
              os.path.join(ROOT, 'docs', 'explain', 'shap', 'shap.json')]
path = next((p for p in candidates if os.path.exists(p)), None)
if path is None:
    st.write('No shap.json yet. Run python surrogate/shap_explain.py.')
    st.stop()
with open(path) as f:
    data = json.load(f)

st.markdown("<div class='lede'>Circles: how much each input matters to the surrogate (mean |SHAP|). "
            'Diamonds: how much it matters to the simulator, from swapping that input between '
            'valid designs and re-running openMotor. Where the two agree, the SHAP ranking is '
            'also the physics ranking.</div>', unsafe_allow_html=True)
st.markdown(f"<span style='color:{SLATE}'>●</span> surrogate (SHAP) &nbsp;&nbsp; "
            f"<span style='color:{ORANGE}'>◆</span> simulator (swap test)", unsafe_allow_html=True)

grain = st.radio('Grain', list(data), horizontal=True, label_visibility='collapsed')
g = data[grain]
agree = g['agreement']
figures([('Designs explained', g['n_explain']), ('Background designs', g['n_background'])] +
        [(f'{label} rho', f"{agree[k]['shap_vs_simulator']:.2f}",
          agree[k]['shap_vs_simulator'] < TRUST) for k, label in OUTPUTS if k in agree])

cols = st.columns(2)
for i, (k, label) in enumerate(OUTPUTS):
    if k not in g['shap_raw']:
        continue
    rho = agree[k]['shap_vs_simulator']
    flag = '' if rho >= TRUST else '  (do not quote this ranking)'
    title = f"{label}: rho {rho:.2f}{flag}"
    col = cols[i % 2]
    show(dumbbell(shares(g['shap_raw'][k]), shares(g['swap']['simulator'][k]), title), col)
    feats = ', '.join(f"{n} {v:.0%}" for n, v in g['shap_features'][k])
    col.caption(f"Model features it leans on most: {feats}. Surrogate's own swap ranking vs "
                f"simulator: rho {agree[k]['surrogate_vs_simulator']:.2f}.")

st.caption(f'rho is the Spearman rank agreement over the inputs; below {TRUST} the SHAP ranking '
           'describes the surrogate, not the motor. Source: ' + os.path.relpath(path, ROOT) +
           ' (rebuild with python surrogate/shap_explain.py --out-dir outputs/shap).')
