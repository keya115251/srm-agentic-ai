# Explaining a design

`design_agent/explain.py` explains a motor design from the simulator. The 2026-11 paper review
flagged an explainability overclaim, so this layer follows one rule: **every claim comes from an
openMotor run of the design, or of a named change to it.** Nothing comes from a surrogate, and no
language model writes the text. Each sentence is a template filled from a number that is also
saved in `facts.json`, so any line of a report can be traced back to where it came from.

```bash
# in one go: match a curve, then explain the final (buildable) design
python design_agent/match_curve.py --target-csv data/k950_target_curve.csv --explain out/k950

# or afterwards, from a saved run
python design_agent/explain.py --results-json run.json --target-csv data/k950_target_curve.csv \
    --out-dir out/k950 [--pick Finocyl]

# any design, with or without a target
python design_agent/explain.py --params-json design.json --out-dir out/mine
```

This writes `report.md` (the text), `facts.json` (every number behind it) and `explain.png`
(thrust with phases shaded, burning area per segment, drivers). A run takes about a minute on
4 cores: one detailed simulation, about 2 per dimension for the drivers, and 4 counterfactual
searches of `--evals` (default 40) simulations each.

## The four parts

**1. Why the curve has its shape.** `simulator_bridge/detailed.py` runs the design once and reads
motorlib's state at every step: each segment's regression, web, burning area (split into core
and end faces), core perimeter and burning length, port area and mass flux. The per-segment areas
sum to motorlib's own Kn exactly (checked in `test/test_explain.py`). The thrust curve is split
into rising, level and falling phases. For each phase the report gives the change in burning area,
Kn and pressure, and which segment and which surface did it. The core change splits exactly into
a perimeter part (the port burning outward, or fins and star points burning away) and a length
part (uninhibited ends burning back), since core area = perimeter x length. Events are placed in
time: a finocyl's fins burning through (when the regression reaches half the fin width) and each
segment burning out. The pressure response is checked against the propellant. For each phase the
report compares the measured ratio of log pressure change to log Kn change with what the burn
rate law predicts, 1/(1-n), using the band of n that the phase's pressure sits in. For example,
KNSB has n = -0.015 between 1.5 and 3.8 MPa, which predicts 0.99, and the K950 design shows 0.99.

**2. What drives it.** Every dimension (grain diameter, throat, exit, and each segment's lengths,
core, fins, points and inhibited ends) is moved by 5% either way, or by one step for whole
numbers, and the motor is re-simulated. The report ranks dimensions by elasticity (% output
change per % input change) for impulse, peak thrust, burn time and peak pressure. With a target,
it also lists the single moves that would lower the match error, along with any alert they would
trip.

**3. Why this design and not the others.** From the matcher's `--save-json`, it takes the best
eligible design of each grain type or stack (from the buildable stage if there is one, since
that is what the matcher picks from). It shows the score terms side by side and the window of the
target's burn where each runner-up loses the most (RMS thrust difference in that window).

**4. Why the match is not closer.** It reports where the remaining error sits (by target phase,
including an "after target burnout" window), the target's peak against the design's, and how
close the design is to each limit (pressure cap, case strength, port/throat ratio, mass flux).
Then it runs counterfactual searches: Nelder-Mead on the simulator from the design, once with
every limit kept (the control) and once with each of these lifted:
- the pressure cap and case strength
- the port/throat and mass flux alerts
- the search envelope, widened 50% each way

A limit is called **binding** only if lifting it beats the control by more than 0.005 and 10%.
If the control alone improves on the design, the report says that this part of the error is
search budget or rounding to buildable sizes. If nothing is binding, it says so, and it says this
is a statement about the model that was tested only for the limits listed.

## Worked examples

Made in the cloud without the laptop's pre-simulated libraries. Single grains come from the
whole-curve model's proposals plus refinement, and stacks are sampled on the spot (24 per layout,
2 layouts each). The designs are therefore a little worse than the benchmark's, but the
explanations are exact for the designs shown.

| target | design explained | match error | main finding |
|---|---|---|---|
| [K950](k950/report.md) | Stack Finocyl-Finocyl-BATES | 0.102 | Rising thrust comes from the ports widening. The fins burn through at 0.34 and 0.44 s. The drop starts when the BATES burns out at 1.65 s. Pressure tracks Kn one-for-one because KNSB's n is about 0 at 1.8 to 2.1 MPa. No limit is binding. A plain re-search reaches 0.081, so 0.02 of the error comes from snapping to buildable sizes. |
| [F16](f16/report.md) | EndBurner | 0.383 | The burning area is exactly constant, so thrust is flat at 14 N. The real motor peaks at 26 N at 0.05 s and falls through its burn, which a constant area cannot follow: 80% of the error is along that falling stretch. No limit is binding. |
| [L851](l851/report.md) | BATES | 0.084 | Level thrust until 1.9 s because perimeter growth (+152 cm^2) and the shrinking length and end faces (-144 cm^2) cancel. After that the losses win. No single 5% move improves the match and no limit is binding, so the L851 hump is beyond a single BATES. |

## SHAP on the surrogates

`surrogate/shap_explain.py` explains the four grain surrogates. SHAP explains the surrogate, not
the motor, so the script also asks the simulator the same question with a swap test. Each input
of a sampled design is replaced by its value in another valid design, both openMotor and the
surrogate are re-run, and the mean |change| is that input's importance. The Spearman rank
agreement (rho) between SHAP and the simulator says whether a SHAP ranking can be quoted as
physics. Compare rankings, not the share values: SHAP measures the spread of predictions, while
the swap test measures the size of changes.

Results ([shap/summary.md](shap/summary.md), [shap/shap.png](shap/shap.png); 80 designs per
grain type, 30 of them simulated for the swap test):

- The surrogates themselves agree with the simulator on what matters. Their own swap-test
  ranking matches the simulator's with rho 0.93 to 1.00 for every grain type and output.
- SHAP rankings agree well (rho 0.87 to 0.96) for Finocyl and Hybrid, and for every grain
  type's peak pressure and peak Kn (0.77 to 0.96).
- One clear exception is BATES peak thrust, with rho 0.20. SHAP puts the throat second, while
  in the simulator the length and inhibited ends matter more. The surrogate is right there
  (rho 1.00); the SHAP attribution is what differs, because the throat's effect works through
  interactions. That SHAP ranking should not be quoted as physics. Star peak thrust (0.76) and
  impulse (0.79) are borderline.
- The consistent physics, from both methods: impulse is driven by length and diameter (how much
  propellant there is), and peak pressure and Kn by the throat first, then length.

## What this does not claim

- The simulator is openMotor (0-D, quasi-steady, erosive burning off by default). "Grounded in the
  simulator" means the explanations are true of that model, not that the model is true of a real
  motor. Comparing them with the mech team's static fires is what the Diagnostic Agent is for.
- The drivers are local: they hold for 5% moves around this design, not across the design space.
  The SHAP results are the global view.
- The counterfactual searches are short (40 simulations by default). "Not binding" means lifting
  the limit did not help within that budget.
