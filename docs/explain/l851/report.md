# Why this design: BATES

Every statement below comes from openMotor simulations of this design or of a named change to it (numbers in facts.json). No surrogate or language model is involved.

**Design.** grain diameter 130.5 mm, throat 17.50 mm, exit 55.50 mm; head end first: BATES (length 184.0 mm, core diameter 65.0 mm, inhibited ends 0).

**Performance.** impulse 3669 Ns, peak thrust 922 N, average 882 N, burn time 4.16 s, peak pressure 2.93 MPa. Alerts: Low exit pressure, nozzle flow may separate.

## Why the curve has this shape

- Thrust follows chamber pressure, and pressure follows Kn (burning area over throat area); how strongly depends on the KNSB burn rate exponent n at that pressure (steady state: pressure ~ Kn^(1/(1-n))). Each phase below gives the burning area, Kn and pressure the simulation logged.
- 0.05 to 1.92 s, thrust level (896 to 911 N, +1.7%). Burning area +1.4% (578 to 586 cm^2), Kn 240 to 244, pressure 2.86 to 2.90 MPa. Main changes: BATES grain core +152 cm^2 from perimeter +44% (the port widens as it burns outward); BATES grain end faces -72 cm^2 (they shrink as the port widens); BATES grain core -72 cm^2 from burning length -16% (its uninhibited ends burn back). Gains (+152 cm^2) and losses (-144 cm^2) nearly cancel, which is what keeps the burning area and thrust level.
- 1.92 to 4.21 s, thrust falling (911 to 727 N, -20%). Burning area -16% (586 to 490 cm^2), Kn 244 to 204, pressure 2.90 to 2.43 MPa. Main changes: BATES grain core +152 cm^2 from perimeter +37% (the port widens as it burns outward); BATES grain core -124 cm^2 from burning length -23% (its uninhibited ends burn back); BATES grain end faces -124 cm^2 (they shrink as the port widens). Losses (-248 cm^2) outweigh gains (+152 cm^2). Pressure moved 0.99 times as much as Kn (log terms); KNSB has n = -0.015 between 1.50 and 3.79 MPa, which predicts 0.99.

## What drives it

- Each dimension was moved by 5% either way (whole numbers by one step) and the motor re-simulated. Elasticity = % change of the output per % change of the dimension.
- Impulse is most sensitive to grain diameter (+2.77), BATES length (+1.24), BATES core diameter (-0.53).
- Peak thrust is most sensitive to grain diameter (+1.10), BATES length (+0.99), BATES core diameter (+0.35).
- Burn time is most sensitive to grain diameter (+1.94), BATES core diameter (-0.94), throat diameter (+0.00).
- Peak pressure is most sensitive to throat diameter (-1.98), grain diameter (+0.89), BATES length (+0.80).
- BATES inhibited ends 0 to 1: impulse -0.1%, peak thrust +5.7%.
- No single 5% move lowers the match error from 0.084: the design sits at a local optimum of every dimension.

## Why this design and not the others

- The target's shape: falling 0.06 to 0.44 s, then rising 0.44 to 1.83 s, then falling 1.83 to 4.26 s.
- BATES has the lowest match error, 0.084 = thrust RMS 0.075 + impulse 0.001 + burn time 0.008. Its curve is level, then falling.
- Finocyl scores 0.088 (+0.004); most of the gap is in the thrust RMS term (0.082 vs 0.075). Its curve is level. Its largest extra error is during target falling (1.83 to 4.26 s): RMS thrust difference 10% of the target's average thrust against 8% for BATES, above the target on average.
- Hybrid scores 0.100 (+0.016); most of the gap is in the thrust RMS term (0.086 vs 0.075). Its curve is rising, then level, then falling, then level. Its largest extra error is during target falling (1.83 to 4.26 s): RMS thrust difference 10% of the target's average thrust against 8% for BATES, above the target on average.

## Why the match is not closer

- Match error 0.084: thrust RMS 0.075, impulse -0.3%, burn time -1.6%, peak thrust -5.9%.
- Where the remaining thrust error sits: 67% during target falling (1.83 to 4.26 s), where the design is below the target by 2% of its average thrust; 16% during target rising (0.44 to 1.83 s), where the design is above the target by 2% of its average thrust.
- The design is at least 15% inside every limit checked (peak mass flux, case strength (min margin of safety), port/throat ratio at ignition (nozzle-end port)).
- Counterfactual searches (30 simulations each, Nelder-Mead from this design). Control with every limit kept: 0.084.
- Pressure cap and case strength lifted: 0.084 (+0.000 vs control), not binding; its best design runs at 3.05 MPa peak.
- Port/throat and mass flux alerts lifted: 0.084 (+0.000 vs control), not binding.
- Search envelope widened 50% each way: 0.084 (+0.000 vs control), not binding.
- No lifted limit beats the control search, so the remaining error is not caused by the pressure or case limits, the alerts or the envelope. It comes from what this grain layout can do with this propellant in this simulator (openMotor is 0-D and erosive burning is off by default), which a different layout or physics would have to change. This is a statement about the model, tested only for the limits listed above.
