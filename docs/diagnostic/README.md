# Diagnostic Agent: groundwork

The aim is to take a static fire's measured curve (thrust, and chamber pressure if the stand logs
it) and the design that was fired, and say which fault best explains the difference, grounded in
the simulator in the same way as `docs/explain/`. Static fires are still a way off, so this first
layer is developed and tested on synthetic firings whose fault is known. The real firings then
validate it, as was promised to the R&D Cell panel.

```bash
python diagnostic_agent/diagnose.py --params-json design.json --measured-csv firing.csv \
    --out-dir out/diag      # CSV columns: time, thrust[, pressure in Pa]
python scripts/diagnostic_benchmark.py --out-dir docs/diagnostic
```

## Fault models (`diagnostic_agent/faults.py`)

Each fault is a change to the motor that openMotor simulates. Nothing is added to the output
curve afterwards.

| fault | how it is simulated | signature |
|---|---|---|
| burn rate offset | a in r = a P^n scaled, every pressure band | shorter or longer burn, thrust level scales with it |
| throat erosion | motorlib's erosion coefficient (m/s per Pa) | pressure and thrust sag late in the burn |
| throat size off (blockage, machining) | throat diameter scaled | pressure up or down, burn time almost unchanged |
| nozzle efficiency loss | nozzle efficiency scaled | thrust down, pressure unchanged |
| core size off (casting) | every core diameter scaled | different shape: more or less initial area and web |
| inhibitor failure | a segment's inhibited ends burn | changes the shape, only for segments designed with inhibited ends |
| erosive burning | threshold model from simulator_bridge/physics.py | extra early thrust from fast port flow (none if the flux never passes 700 kg/m^2/s) |

Cracks and liner debonds are not modelled yet. Adding burning area to motorlib without the
matching propellant volume creates gas from nothing: in a test, +20% area gave +23% impulse from
the same propellant. A crack needs a real geometry change, such as a slot or an outer burning
surface, so it is left for later.

## Diagnosis (`diagnostic_agent/diagnose.py`)

1. The measured curve is aligned to the simulation at ignition (the 5%-of-peak crossing,
   interpolated between samples).
2. The misfit is the RMS difference over the burn as a fraction of the measured average. It is
   computed for thrust and for pressure, and their mean is used when both are measured.
3. Hypotheses:
   - **nominal**: the design as it is
   - **burn rate only**: the burn rate scale is fitted. KNSB's rate depends on the batch, so
     every firing will show some offset, and this is the baseline.
   - **burn rate + each fault**: both are fitted together by Nelder-Mead on the simulator, with
     45 simulations each
   - **burn rate + inhibitor failure**: one hypothesis for each inhibited segment
4. A fault counts as **supported** only if it lowers the burn-rate-only misfit by at least 25%.
   Hypotheses within 15% of the best misfit are reported as **not distinguishable** with this
   data, rather than ranked as if one were clearly better.
5. The output is the verdict, the fitted sizes (for example "throat erosion 7.8e-11 m/s/Pa,
   burn rate x1.029"), every hypothesis's misfit, and a plot of the measured curve against the
   best hypotheses.

A diagnosis takes about 1 to 2 minutes on 4 cores (around 300 simulations).

## Causes, checks and fixes (`diagnostic_agent/advise.py`)

A diagnosis says which simulated fault fits. The knowledge base turns that into what could have
caused it, what to check on the hardware after the firing, and how to fix it. Every line cites
its source:
- [knowledge/failure_modes.yaml](../../diagnostic_agent/knowledge/failure_modes.yaml): 12 failure modes
- [knowledge/sources.yaml](../../diagnostic_agent/knowledge/sources.yaml): the sources

The sources are Nakka's KNSB, burn rate, SRM tip sheet and nozzle correction pages, his KDX-001
casing burst report, NASA SP-8115 and SP-8073, the TU Delft KNSB thesis, and our own mech
thesis. The entries are short paraphrases, not quotations.

Retrieval has two routes, and neither uses a language model:
1. **Fitted faults.** Entries are tagged with the fault they explain, including the burn rate's
   direction. The verdict, faults tied with it, the runner-up and a burn rate offset of more
   than 2% each pull in their entries, strongest evidence first.
2. **What the simulator cannot explain.** If the best hypothesis still misses by more than 4%,
   the leftover difference is described in words: where in the burn it is largest, above or
   below, a slow or triangular start, oscillation at start-up, an early end. Those words are
   matched with BM25 against the entries for failure modes the simulator does not model: voids,
   cracks and debonds, late ignition of segment faces, chuffing, and casing or liner failure.

`diagnose.py` writes this into `report.md` after the diagnosis. The mech team's own post-firing
findings should be added to the knowledge base as they come, citing their test reports. The
checks are tied to the measurements the test procedure already plans: grain mass and dimensions
before firing, and throat diameter before and after.

## Example

[example/](example/) is a fake L851 BATES firing with throat erosion of 1.2e-10 m/s/Pa and
burn rate x0.970, plus tolerance, lag and noise. Its [report.md](example/report.md) shows the
whole output. The diagnosis is throat erosion
1.19e-10 m/s/Pa with burn rate x0.966, a misfit of 2.5% against 11.5% for a burn rate offset
alone. The next best is a throat size error at 4.9%. In the plot the pressure trace is what
separates them: only erosion makes the pressure fall steadily through the burn.

![diagnosis](example/diagnosis.png)

## Synthetic benchmark

`scripts/diagnostic_benchmark.py` makes 17 fake firings across 3 designs (the K950 stack, the
K950 finocyl and the L851 BATES from `docs/explain/`). Each has one known fault at a moderate size,
or no fault. On top of that come nuisances the diagnoser is not told about: a burn rate offset
with 3% spread, size tolerances (0.1 mm, throat 0.05 mm), 15 ms sensor lag, 1% noise and 200 Hz
sampling. The thresholds (25% support, 15% tie) were set before the run and not tuned to it. Full
table: [benchmark.md](benchmark.md).

| measured | right verdict | right fault in top 2 | fitted size error (right cases) |
|---|---|---|---|
| thrust and pressure | 13/17 | 16/17 | median 1% |
| thrust only | 7/17 | 15/17 | median 0% |

By fault, with pressure:
- no fault 3/3
- throat size 3/3
- nozzle efficiency 3/3
- core size 3/3
- throat erosion 1/3
- inhibitor failure 0/2

What the misses say:
- **Throat erosion and inhibitor failure** are often the best fault but fall short of the 25%
  support bar. At these sizes their effect on the curve is about as large as the unknown size
  tolerances and burn rate spread. The diagnoser then says "burn rate offset only" rather than
  claiming a fault, which is the safe way to miss. They are in the top 2 in 4 of 5 cases.
- **Without pressure, throat size cannot be seen.** KNSB's burn rate barely depends on pressure
  between 1.5 and 3.8 MPa (n = -0.015), so a different throat changes the pressure but hardly
  the thrust. This is a concrete argument for keeping the pressure transducer on the stand: with
  it, right verdicts go from 7/17 to 13/17.
- These firings come from the same simulator that the diagnoser fits, so the numbers are an upper
  bound. Real firings add physics the model does not have.

## Next steps

- When the mech team fires, run `diagnose.py` on each firing. If the first firing's burn rate
  offset is used to calibrate the model before predicting the second motor (the held-out test
  agreed for the 2-motor plan), the diagnosis of the second firing becomes a real check.
- Add a crack/debond geometry and a nozzle-blockage-during-burn (slag) model.
- Optional LLM wording on top of the retrieved entries, constrained to their text and citations.
- Grow the knowledge base with the team's own firings, and read the full NASA SP-8000 texts
  (only their abstracts are used now, because the PDFs are scans).
