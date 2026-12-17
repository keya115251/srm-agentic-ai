# Diagnostic Agent: synthetic benchmark

Fake firings with one known fault plus unknown burn rate spread (3%), size tolerances (0.1 mm, throat 0.05 mm), 15 ms sensor lag and 1% noise (scripts/diagnostic_benchmark.py). Right = the verdict names the injected fault ("burn rate offset only" for no fault); top-2 = it is among the two best fault hypotheses.

**with pressure**: 13/17 right, 16/17 top-2, median fitted size error 1%, 53 s per diagnosis.

**thrust only**: 7/17 right, 15/17 top-2, median fitted size error 0%, 53 s per diagnosis.

| design | injected | with pressure | thrust only |
|---|---|---|---|
| K950 stack (Finocyl-Finocyl-BATES) | burn rate x0.993 | burn rate offset only (right) | burn rate offset only (right) |
| K950 stack (Finocyl-Finocyl-BATES) | throat erosion 9.41e-11 m/s/Pa, burn rate x0.979 | burn rate offset only (wrong) | burn rate offset only (wrong) |
| K950 stack (Finocyl-Finocyl-BATES) | throat diameter x0.941, burn rate x0.990 | throat_scale (right) | burn rate offset only (wrong) |
| K950 stack (Finocyl-Finocyl-BATES) | nozzle efficiency x0.890, burn rate x1.014 | nozzle_efficiency (right) | nozzle_efficiency (right) |
| K950 stack (Finocyl-Finocyl-BATES) | core diameter x1.031, burn rate x1.066 | core_scale (right) | core_scale (right) |
| K950 stack (Finocyl-Finocyl-BATES) | inhibitor failed on segment 3, burn rate x1.000 | burn rate offset only (wrong) | burn rate offset only (wrong) |
| K950 Finocyl | burn rate x1.006 | burn rate offset only (right) | burn rate offset only (right) |
| K950 Finocyl | throat erosion 1.38e-10 m/s/Pa, burn rate x1.014 | ambiguous (wrong) | burn rate offset only (wrong) |
| K950 Finocyl | throat diameter x1.069, burn rate x0.976 | throat_scale (right) | burn rate offset only (wrong) |
| K950 Finocyl | nozzle efficiency x0.863, burn rate x1.013 | nozzle_efficiency (right) | nozzle_efficiency (right) |
| K950 Finocyl | core diameter x0.941, burn rate x0.965 | core_scale (right) | core_scale (right) |
| K950 Finocyl | inhibitor failed on segment 1, burn rate x0.975 | burn rate offset only (wrong) | burn rate offset only (wrong) |
| L851 BATES | burn rate x1.023 | burn rate offset only (right) | burn rate offset only (right) |
| L851 BATES | throat erosion 1.33e-10 m/s/Pa, burn rate x1.009 | throat_erosion (right) | burn rate offset only (wrong) |
| L851 BATES | throat diameter x1.068, burn rate x0.983 | throat_scale (right) | burn rate offset only (wrong) |
| L851 BATES | nozzle efficiency x0.887, burn rate x0.981 | nozzle_efficiency (right) | ambiguous (wrong) |
| L851 BATES | core diameter x1.066, burn rate x0.990 | core_scale (right) | ambiguous (wrong) |
