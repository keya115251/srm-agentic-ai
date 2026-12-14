# Curve matcher interface

Two pages live here:

- `ui/demo.html`, the poster demo: one self-contained page on dummy data. An exploded
  3D motor (forward closure, grain segments with burnback contours and inhibited
  ends, case, nozzle) you drag to turn and scroll to pull apart. Panels hold the
  target (class, profile, burn time, any of the 20 propellants with their real
  density and burn-rate constants, optional peak-thrust term), the ranked designs
  (single grains, 2 and 3 segment stacks, end-burners), the thrust, pressure and Kn
  curves with a burn clock, and the score equations. Fire plays the burn with a
  nozzle plume; Hide panels and Save image (3x PNG with tags) are for the poster.
  Nothing is simulated; scores use the same formula as `thrust_match()`. Open it with
  `.venv\Scripts\python.exe ui\run_demo.py` or by double-clicking it (needs
  internet for three.js, KaTeX and fonts).
- `ui/app.py`, the working tool described below, which runs the real matcher.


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
