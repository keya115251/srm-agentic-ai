# Why this design: Stack Finocyl-Finocyl-BATES

Every statement below comes from openMotor simulations of this design or of a named change to it (numbers in facts.json). No surrogate or language model is involved.

**Design.** grain diameter 65.5 mm, throat 23.00 mm, exit 40.50 mm; head end first: Finocyl (length 159.0 mm, core diameter 19.0 mm, number of fins 4, fin width 5.0 mm, fin length 9.5 mm, inhibited ends 0) + Finocyl (length 79.0 mm, core diameter 30.5 mm, number of fins 5, fin width 6.5 mm, fin length 7.0 mm, inhibited ends 2) + BATES (length 155.0 mm, core diameter 40.0 mm, inhibited ends 1).

**Performance.** impulse 1813 Ns, peak thrust 1148 N, average 934 N, burn time 1.94 s, peak pressure 2.12 MPa. Alerts: Low exit pressure, nozzle flow may separate.

## Why the curve has this shape

- Thrust follows chamber pressure, and pressure follows Kn (burning area over throat area); how strongly depends on the KNSB burn rate exponent n at that pressure (steady state: pressure ~ Kn^(1/(1-n))). Each phase below gives the burning area, Kn and pressure the simulation logged.
- 0.02 to 1.26 s, thrust rising (962 to 1145 N, +19%). Burning area +17% (629 to 737 cm^2), Kn 151 to 177, pressure 1.81 to 2.12 MPa. Main changes: BATES (segment 3, nozzle end) core +90 cm^2 from perimeter +47% (the port widens as it burns outward); Finocyl (segment 1, head end) core +76 cm^2 from perimeter +37% (the port widens as it burns outward). Gains (+201 cm^2) outweigh losses (-92 cm^2). At 0.34 s the fins of the Finocyl (segment 1, head end) have burned through (regression reaches half the fin width, 2.5 mm). At 0.44 s the fins of the Finocyl (segment 2) have burned through (regression reaches half the fin width, 3.2 mm). Pressure moved 0.99 times as much as Kn (log terms); KNSB has n = -0.015 between 1.50 and 3.79 MPa, which predicts 0.99.
- 1.26 to 1.97 s, thrust falling (1145 to 60 N, -95%). Burning area -79% (737 to 158 cm^2), Kn 177 to 38, pressure 2.12 to 0.30 MPa. Main changes: BATES (segment 3, nozzle end) -292 cm^2 at burnout; Finocyl (segment 2) core -151 cm^2 from perimeter -89% (the burning front reaches the case wall in places); Finocyl (segment 1, head end) core -116 cm^2 from perimeter -45% (the burning front reaches the case wall in places). Losses (-605 cm^2) outweigh gains (+25 cm^2). At 1.65 s the BATES (segment 3, nozzle end) burns out (its web is used up), taking 292 cm^2 of burning surface with it. Pressure moved 1.27 times as much as Kn (log terms); the pressure crosses KNSB burn rate bands here, so no single n applies.

## What drives it

- Each dimension was moved by 5% either way (whole numbers by one step) and the motor re-simulated. Elasticity = % change of the output per % change of the dimension.
- Impulse is most sensitive to grain diameter (+2.94), Finocyl seg 1 length (+0.53), BATES seg 3 core diameter (-0.43).
- Peak thrust is most sensitive to grain diameter (+0.76), Finocyl seg 1 length (+0.45), BATES seg 3 length (+0.43).
- Burn time is most sensitive to grain diameter (+1.88), throat diameter (-0.13), nozzle exit diameter (-0.13).
- Peak pressure is most sensitive to throat diameter (-1.98), grain diameter (+0.69), Finocyl seg 1 length (+0.40).
- Finocyl seg 1 number of fins 4 to 3: impulse -2.5%, peak thrust -2.9%; 4 to 5: impulse +1.2%, peak thrust +1.0%.
- Finocyl seg 1 inhibited ends 0 to 1: impulse -0.2%, peak thrust +0.9%.
- Finocyl seg 2 number of fins 5 to 4: impulse +0.6%, peak thrust -1.4%; 5 to 6: impulse -0.9%, peak thrust +0.4%.
- Finocyl seg 2 inhibited ends 2 to 1: impulse -0.0%, peak thrust -2.4%.
- BATES seg 3 inhibited ends 1 to 0: impulse +0.0%, peak thrust -1.9%; 1 to 2: impulse -0.0%, peak thrust +1.9%.
- Single moves that lower the match error from 0.102: BATES seg 3 core diameter -5% (0.087, peak pressure -1.0%); Finocyl seg 1 length +5% (0.092, peak pressure +2.0%); BATES seg 3 length +5% (0.093, peak pressure +1.9%); Finocyl seg 2 length +5% (0.095, peak pressure +1.1%). A move that helps but trips an alert or the pressure limit marks a limit that is holding the design back.

## Why this design and not the others

- The target's shape: level 0.01 to 0.23 s, then rising 0.23 to 1.02 s, then falling 1.02 to 1.91 s.
- Stack Finocyl-Finocyl-BATES has the lowest match error, 0.102 = thrust RMS 0.079 + impulse 0.012 + burn time 0.010. Its curve is rising, then falling.
- Finocyl scores 0.108 (+0.005); most of the gap is in the thrust RMS term (0.094 vs 0.079). Its curve is level, then falling. Its largest extra error is during target level (0.01 to 0.23 s): RMS thrust difference 15% of the target's average thrust against 11% for Stack Finocyl-Finocyl-BATES, below the target on average.
- Star scores 0.112 (+0.010); most of the gap is in the thrust RMS term (0.101 vs 0.079). Its curve is level, then rising, then falling. Its largest extra error is during target falling (1.02 to 1.91 s): RMS thrust difference 13% of the target's average thrust against 10% for Stack Finocyl-Finocyl-BATES, below the target on average.

## Why the match is not closer

- Match error 0.102: thrust RMS 0.079, impulse -2.5%, burn time +2.1%, peak thrust -4.8%.
- Where the remaining thrust error sits: 71% during target falling (1.02 to 1.91 s), where the design is below the target by 4% of its average thrust; 21% during target level (0.01 to 0.23 s), where the design is below the target by 6% of its average thrust.
- The design is at least 15% inside every limit checked (port/throat ratio at ignition (nozzle-end port), peak mass flux, case strength (min margin of safety)).
- A plain re-search from this design with every limit kept already reaches 0.081, so 0.022 of the error is search budget or rounding to buildable sizes, not a limit.
- Counterfactual searches (30 simulations each, Nelder-Mead from this design). Control with every limit kept: 0.081.
- Pressure cap and case strength lifted: 0.081 (+0.000 vs control), not binding; its best design runs at 2.09 MPa peak.
- Port/throat and mass flux alerts lifted: 0.081 (+0.000 vs control), not binding.
- Search envelope widened 50% each way: 0.081 (+0.000 vs control), not binding.
- No lifted limit beats the control search, so the remaining error is not caused by the pressure or case limits, the alerts or the envelope. It comes from what this grain layout can do with this propellant in this simulator (openMotor is 0-D and erosive burning is off by default), which a different layout or physics would have to change. This is a statement about the model, tested only for the limits listed above.
