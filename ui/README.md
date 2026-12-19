# Curve matcher interface

## The design tool (main interface)

`ui/tool.html` is the poster demo's page on the real tools: the same dark layout,
exploded 3D motor, burn clock and Input / Output / Details rail, with two more rail
sections. Start it with

```
.venv\Scripts\python.exe ui\server.py
```

and it opens at http://127.0.0.1:8600 (needs internet for three.js, KaTeX and fonts, like
the demo). `ui/server.py` is a plain standard-library server; `ui/tool_api.py` runs the
tools as their own processes and turns their output into what the page draws.

- **Input**: motor class, curve shape, burn time, propellants (several are compared),
  peak-thrust scoring and erosive burning (uncalibrated, k 0.5), then a real
  `design_agent/match_curve.py` search (a few minutes per propellant; the matcher's own
  log shows under the button). Saved runs open from the list at the top.
- **Output** and **Details**: the ranked designs from the matcher, ideal or buildable sizes,
  thrust, pressure and Kn from openMotor, the 90% error band on the final design, how each
  design was found and its alerts.
- **04 Explain**: `design_agent/explain.py` on the selected design: burning area per
  segment with phases and events, the elasticity grid, why it beat the other grain types,
  where the remaining error sits, distance to each limit and the counterfactual searches.
  The matcher explains its final design itself, so that one opens at once.
- **05 Diagnose**: a synthetic firing of the selected design with a fault you choose (or a
  stand CSV), run through `diagnostic_agent/diagnose.py`: fits over the measurement, every
  hypothesis tried, and the cited causes, checks and fixes.

If Windows reports "the paging file is too small", set fewer workers before starting:
`set SRM_TOOL_WORKERS=2` (cmd) or `$env:SRM_TOOL_WORKERS=2` (PowerShell).

Rocket mode is still demo-only. Runs are shared with the Streamlit pages below.

## Other pages

Two more pages live here:

- `ui/demo.html`, the poster demo: one self-contained page on dummy data. It opens on a
  home screen that draws the target thrust curve as you set the class, shape, burn
  time and propellant (any of the 20, with real density and burn-rate constants).
  A second input mode starts from the rocket instead (dry mass, body diameter, drag
  coefficient, rail length, target apogee, g limit, rail exit speed) and previews the
  flight; its search lists the lightest motor per grain type that stays within the
  limits, with an altitude plot. Ticking several propellants compares them and
  reports the best, with a table to switch between them. Designs found by the
  whole-curve surrogate are marked in Details.
  Results come in ideal and buildable sizes (catalogue grain diameters, drill-size
  throats, whole-mm lengths), with a 90% error band on the curve and apogee from
  burn-rate and size variation. Rocket mode adds motor hardware sized from pressure
  and ranks by whole-motor mass. Erosive burning is an option, off by default.
  Searching brings in an exploded 3D motor (forward closure, grain segments with
  burnback contours and inhibited ends, case, nozzle) drawn at its real size relative
  to the other designs, with a scale bar. Drag to turn; zoom and spread controls sit
  on the left (scroll also zooms). The right rail has Input, Output (ranked designs,
  thrust, pressure and Kn with a burn clock) and Details (dimensions, error breakdown,
  equations). Fire plays the burn with a nozzle plume; Hide panels and Save image
  (3x PNG with tags and scale bar) are for the poster. Nothing is simulated; scores
  use the same formula as `thrust_match()`. Open it with
  `.venv\Scripts\python.exe ui\run_demo.py` or by double-clicking it (needs
  internet for three.js, KaTeX and fonts).
- `ui/app.py`, the working tool described below, which runs the real matcher.


A local Streamlit app with four pages (top bar):

- **Match a curve**: the interface to `design_agent/match_curve.py` (below).
- **Explain**: why a design's curve has its shape (phases, burning area per segment,
  events such as fins burning through), what drives it (elasticity grid and the match
  error after each 5% move), why it beat the other grain types, and what keeps it from
  matching better (where the error sits, distance to each limit, counterfactual
  searches). Reads what `design_agent/explain.py` writes; explains any design of a
  matcher run on request, opens saved explanations (including `docs/explain/`), or a
  design JSON you upload.
- **Diagnose**: pick the design that was fired, give the firing (a stand CSV with
  time, thrust and optional pressure, or a synthetic firing with a chosen fault, build
  variation, sensor lag and noise), and run `diagnostic_agent/diagnose.py`. Shows the
  fits over the measurement, every hypothesis tried and the cited causes, checks and
  fixes from the failure-mode knowledge base. Past diagnoses are kept.
- **Surrogate SHAP**: what each surrogate relies on (SHAP) next to what drives the
  simulator (swap test), with the rank agreement; reads `outputs/shap/shap.json` if
  present, else `docs/explain/shap/shap.json`.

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
- **Propellant and output** (sidebar): one or several propellants (several are
  compared), whole-curve model proposals, buildable sizes, error band simulations and
  explaining the final design, all on by default.
- **Results**: the best eligible design per grain type and per stack, ranked by
  `nRMSE + 0.5 |impulse error| + 0.5 |burn time error|`, their thrust curves over the
  target, the chosen design's dimensions, and on request a fresh simulation of its
  chamber pressure and Kn. The final design shows its 90% error band, and any design
  can be sent to the Explain or Diagnose page.

Every run is saved in `ui/runs/<date-time>/` (target, settings, log, results JSON and
explanations; diagnoses in `ui/runs/diagnose-<date-time>/`; not committed) and can be opened again from the Run menu.
