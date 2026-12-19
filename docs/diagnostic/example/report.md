# Diagnosis

- Measured vs designed: misfit 19.1% of the measured average (thrust and pressure).
- A burn rate offset alone (burn rate x0.951) brings it to 11.5%; every fault below is fitted together with its own burn rate scale and has to do clearly better than that (a 25% lower misfit) to count as supported.
- Best explanation: burn rate + throat eroding during the burn (burn rate x0.966, throat erosion 1.19e-10 m/s/Pa), misfit 2.5%, 79% below burn rate only.
- All hypotheses: burn rate + throat eroding during the burn 2.5%; burn rate + throat diameter not as designed (blockage or machining) 4.9%; burn rate + core diameter not as designed (casting) 8.4%; burn rate + nozzle losing thrust (efficiency below design) 8.9%; burn rate + erosive burning in fast port flow 8.9%; burn rate only 11.5%; nominal 19.1%.

![diagnosis](diagnosis.png)

## What could cause it, what to check, how to fix it

### Nozzle throat eroding during the burn

Why: the diagnosis: burn rate + throat eroding during the burn. Signature: Pressure falls steadily through the burn below prediction while thrust sags less; the throat is larger after the firing.

Possible causes:
- A throat that widens during the burn lowers Kn, so pressure drops over time; a pressure deviation of this kind points to throat area change rather than burn rate. [6][5]
- Nozzle liner materials can erode unevenly, worst at interfaces between materials, and graphite inserts can crack and be ejected. [4]

Check after the firing:
- Measure the throat diameter before and after the firing (planned in the test procedure); the change should match the fitted erosion. [6]
- Inspect the throat and any insert or material interface for uneven erosion, cracking or missing pieces. [4]

Fixes:
- Use a more erosion-resistant throat material or insert, and set the fitted erosion coefficient in the simulator for later predictions. [4][5]

### Propellant burns slower than the model

Why: the fitted burn rate is x0.966. Signature: Lower pressure and thrust than predicted and a longer burn, with the curve shape unchanged.

Possible causes:
- Moisture left in the sorbitol or the cast propellant lowers the burn rate coefficient a (the pressure exponent is unaffected). [2]
- Coarse (granular) potassium nitrate burns slower at every pressure than finely ground, dried oxidizer. [2][1]
- Poor blending or impure ingredients (for example anti-caking agent in the KN) lower the burn rate; predicted pressure assumes dry, pure, well-blended ingredients and is an upper limit. [3][2]
- Less oxidizer than the 65/35 formulation slows burning. [2]

Check after the firing:
- Weigh the grains before firing and compare density with the ideal 1.841 g/cc. [2][6]
- Check the KN: discoloured propellant, or a saturated KN solution well above neutral pH, points to impurities. [2]

Fixes:
- Dry the sorbitol (desiccator) and store cured grains below about 50% relative humidity. [2]
- Grind and dry the oxidizer, mix thoroughly, and recalibrate the burn rate from this firing before predicting the next motor. [2]

References:
1. Richard Nakka, Solid Propellant Burn Rate, Richard Nakka's Experimental Rocketry Web Site, https://www.nakka-rocketry.net/burnrate.html
2. Richard Nakka, Potassium Nitrate / Sorbitol propellant (KNSB), Richard Nakka's Experimental Rocketry Web Site, https://nakka-rocketry.net/sorb.html
3. Richard Nakka, SRM (spreadsheet) tip sheet, Richard Nakka's Experimental Rocketry Web Site, https://www.nakka-rocketry.net/soft/SRM_tip_sheet.pdf
4. R. A. Ellis, R. B. Keller Jr., Solid Rocket Motor Nozzles (NASA SP-8115), 1975, https://ntrs.nasa.gov/citations/19760013126
5. This repository's simulator and fault models, simulator_bridge/, diagnostic_agent/faults.py
6. Mech thesis part 1: SRM test stand (this project), project files, srm_report/mech_thesis
