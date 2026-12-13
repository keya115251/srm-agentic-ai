# Curve matcher interface

A local Streamlit page around `design_agent/match_curve.py`. Pick a target, set the
search, run it, and compare the best design of each grain type and mixed grain stack
against the target.

## Start it

From the repository root, with the project venv:

```
.venv\Scripts\python.exe -m pip install streamlit plotly
.venv\Scripts\python.exe ui\run.py
```

It opens at http://localhost:8501. `ui\run.py` only adds the plain light theme;
`streamlit run ui\app.py` works too. openMotor is found on `PYTHONPATH`, then
`OPENMOTOR_DIR`, then an `openMotor` clone next to this repository.

## What it does

- **Target**: upload a CSV with `time` and `thrust` columns, pick a curve from `data/`,
  or pick a motor class. A class target is a simple curve with the class's middle
  impulse (for example H gives 226 Ns), the burn time you set and a neutral,
  progressive, regressive or boost-then-sustain shape; the run is also held to that
  class (`--motor-class`).
- **Search** (sidebar): grain types, stack layouts (every two-segment mix by default,
  longer ones typed in), designs sampled per layout, grain diameter range
  (`--diameter-mm`), pressure limit, case hardware for the structural checks, and the
  Nelder-Mead refinement. Each run calls `match_curve.py` in its own process with
  these flags, so results are the same as on the command line.
- **Results**: the best eligible design per grain type and per stack, ranked by
  `nRMSE + 0.5 |impulse error| + 0.5 |burn time error|`, their thrust curves over the
  target, the chosen design's dimensions, and on request a fresh simulation of its
  chamber pressure and Kn.

Every run is saved in `ui/runs/<date-time>/` (target, settings, log, results JSON; not
committed) and can be opened again from the Run menu.
