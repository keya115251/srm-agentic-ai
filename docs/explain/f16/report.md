# Why this design: EndBurner

Every statement below comes from openMotor simulations of this design or of a named change to it (numbers in facts.json). No surrogate or language model is involved.

**Design.** grain diameter 37.5 mm, throat 4.80 mm, exit 12.00 mm; head end first: EndBurner (length 47.0 mm).

**Performance.** impulse 72 Ns, peak thrust 14 N, average 14 N, burn time 5.08 s, peak pressure 0.87 MPa. Alerts: Low exit pressure, nozzle flow may separate.

## Why the curve has this shape

- Thrust follows chamber pressure, and pressure follows Kn (burning area over throat area); how strongly depends on the KNSB burn rate exponent n at that pressure (steady state: pressure ~ Kn^(1/(1-n))). Each phase below gives the burning area, Kn and pressure the simulation logged.
- 0.01 to 5.09 s, thrust level (14 to 14 N, +0.0%). Burning area +0.0% (11 to 11 cm^2), Kn 61 to 61, pressure 0.87 to 0.87 MPa.

## What drives it

- Each dimension was moved by 5% either way (whole numbers by one step) and the motor re-simulated. Elasticity = % change of the output per % change of the dimension.
- Impulse is most sensitive to grain diameter (+3.14), nozzle exit diameter (-1.12), EndBurner length (+0.99).
- Peak thrust is most sensitive to grain diameter (+2.64), nozzle exit diameter (-1.12), throat diameter (+0.48).
- Burn time is most sensitive to EndBurner length (+1.00), grain diameter (+0.50), throat diameter (-0.47).
- Peak pressure is most sensitive to throat diameter (-1.53), grain diameter (+1.52), nozzle exit diameter (+0.00).
- Single moves that lower the match error from 0.383: nozzle exit diameter -5% (0.361); EndBurner length +5% (0.374); throat diameter +5% (0.379, peak pressure -7.2%). A move that helps but trips an alert or the pressure limit marks a limit that is holding the design back.

## Why this design and not the others

- The target's shape: falling 0.05 to 4.89 s.
- EndBurner has the lowest match error, 0.383 = thrust RMS 0.323 + impulse 0.023 + burn time 0.037. Its curve is level.
- Stack EndBurner-BATES scores 0.997 (+0.614); most of the gap is in the burn time term (0.421 vs 0.037). Its curve is level. Its largest extra error is during after target burnout (4.89 to 14.89 s): RMS thrust difference 38% of the target's average thrust against 42% for EndBurner, above the target on average.
- Star scores 1.539 (+1.156); most of the gap is in the thrust RMS term (0.964 vs 0.323). Its curve is rising, then falling. Its largest extra error is during target falling (2.52 to 4.89 s): RMS thrust difference 88% of the target's average thrust against 30% for EndBurner, below the target on average.

## Why the match is not closer

- Match error 0.383: thrust RMS 0.323, impulse -4.7%, burn time -7.4%, peak thrust -46%.
- Where the remaining thrust error sits: 37% during target falling (2.52 to 4.89 s), where the design is above the target by 18% of its average thrust; 22% during target falling (0.05 to 0.68 s), where the design is below the target by 42% of its average thrust.
- Peak: the target peaks at 26 N at 0.05 s, where the design gives 14 N; the design's own peak is 14 N at 0.01 s. A short peak weighs little in the score, which integrates over the burn.
- The design is at least 15% inside every limit checked (peak mass flux, case strength (min margin of safety)).
- A plain re-search from this design with every limit kept already reaches 0.360, so 0.023 of the error is search budget or rounding to buildable sizes, not a limit.
- Counterfactual searches (30 simulations each, Nelder-Mead from this design). Control with every limit kept: 0.360.
- Pressure cap and case strength lifted: 0.360 (+0.000 vs control), not binding; its best design runs at 0.83 MPa peak.
- Port/throat and mass flux alerts lifted: 0.360 (+0.000 vs control), not binding.
- Search envelope widened 50% each way: 0.360 (+0.000 vs control), not binding.
- No lifted limit beats the control search, so the remaining error is not caused by the pressure or case limits, the alerts or the envelope. It comes from what this grain layout can do with this propellant in this simulator (openMotor is 0-D and erosive burning is off by default), which a different layout or physics would have to change. This is a statement about the model, tested only for the limits listed above.
