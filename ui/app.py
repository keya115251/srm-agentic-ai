"""
Local interface for the solid motor design tools.

Pages:
  Match a curve   design_agent/match_curve.py: target in, best design per
                  grain type and stack out, with error bands
  Explain         design_agent/explain.py: why a design's curve has its
                  shape, what drives it, why it beat the others, what keeps
                  it from matching better
  Diagnose        diagnostic_agent/diagnose.py and advise.py: a firing's
                  measured curve in, fitted faults and cited causes and fixes
  Surrogate SHAP  surrogate/shap_explain.py: what the surrogates rely on,
                  checked against the simulator

Start it from the repository root:
    streamlit run ui/app.py      (or python ui/run.py for the plain theme)
"""
import streamlit as st

from common import CSS, find_openmotor

st.set_page_config(page_title='SRM design tools', layout='wide')
st.markdown(CSS, unsafe_allow_html=True)
find_openmotor()

page = st.navigation([
    st.Page('views/match.py', title='Match a curve', default=True),
    st.Page('views/explain.py', title='Explain'),
    st.Page('views/diagnose.py', title='Diagnose'),
    st.Page('views/shap.py', title='Surrogate SHAP'),
], position='top')
page.run()
