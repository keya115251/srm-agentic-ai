"""
Fault models for the Diagnostic Agent: what can go wrong between a design
and its static fire, each written as a change to the openMotor simulation
of the design, so a measured curve can be compared with the curve each
fault would produce.

    from diagnostic_agent.faults import simulate_faulted
    sim = simulate_faulted(design_params, {'burn_rate': 1.08, 'throat_erosion': 3e-11})

Fault keys (any combination; absent means nominal):

  burn_rate          Burn rate scale (a in r = a P^n, every pressure band).
                     KNSB's rate depends on how it was cast and cooked, so
                     some offset is expected in every firing; the diagnoser
                     always fits it alongside the fault under test.
  throat_erosion     Throat widening rate, m/s per Pa of chamber pressure
                     (motorlib's own model). Pressure and thrust sag late in
                     the burn.
  throat_scale       Throat diameter as built / as designed. Below 1: a
                     partly blocked or undersized throat (slag, machining);
                     above 1: oversized. Pressure scales by about
                     scale^(-2/(1-n)).
  nozzle_efficiency  Nozzle efficiency as built / as designed (0.94 design):
                     misaligned or rough nozzle, divergence losses. Thrust
                     scales, pressure does not.
  inhibitor_failure  Index of a segment whose inhibited ends burn after all
                     (the inhibitor came off). Only segments designed with
                     inhibited ends qualify. Exact in the simulator.
  core_scale         Core diameter as cast / as designed, every perforated
                     segment (mandrel or shrinkage). Exact in the simulator.
  erosive            Erosive burning coefficient k (onset 700 kg/m^2/s;
                     simulator_bridge/physics.py). More thrust early, from
                     segments with fast port flow.

Every fault acts on the motor motorlib simulates; nothing is applied to the
output curve afterwards.

Not modelled yet: cracks and liner debonds. Adding burning area to
motorlib's geometry without the matching propellant volume creates gas from
nothing (tried: +20% area gave +23% impulse from the same propellant), so a
crack needs a real geometry change (an extra slot or an outer burning
surface), left for later.
"""
import copy

import numpy as np

from simulator_bridge import physics
from simulator_bridge.detailed import as_stack
from simulator_bridge.stack_motor import build_stack_motor

DESIGN_NOZZLE_EFFICIENCY = 0.94
EROSIVE_ONSET = 700.0  # kg/m^2/s, physics.KEYS['erosive_g']

# name: (bounds for the fit, nominal value, short description)
FAULTS = {
    'burn_rate': ((0.75, 1.30), 1.0, 'burn rate off from the propellant model'),
    'throat_erosion': ((0.0, 2e-10), 0.0, 'throat eroding during the burn'),
    'throat_scale': ((0.85, 1.15), 1.0, 'throat diameter not as designed (blockage or machining)'),
    'nozzle_efficiency': ((0.75, 1.0), 1.0, 'nozzle losing thrust (efficiency below design)'),
    'core_scale': ((0.85, 1.15), 1.0, 'core diameter not as designed (casting)'),
    'erosive': ((0.0, 2.0), 0.0, 'erosive burning in fast port flow'),
    'inhibitor_failure': (None, None, 'an inhibited grain end burning'),
}


def faulted_stack(params: dict, faults: dict) -> dict:
    """The design's stack params with the geometric faults applied."""
    s = copy.deepcopy(as_stack(params))
    if faults.get('throat_scale', 1.0) != 1.0:
        s['throat'] *= faults['throat_scale']
    if faults.get('core_scale', 1.0) != 1.0:
        for seg in s['segments']:
            if 'coreDiameter' in seg:
                seg['coreDiameter'] *= faults['core_scale']
                if seg['type'] == 'Finocyl':  # fins keep their size
                    seg['finLength'] = min(seg['finLength'],
                                           (s['diameter'] - seg['coreDiameter']) / 2 * 0.95)
    j = faults.get('inhibitor_failure')
    if j is not None:
        s['segments'][int(j)]['inhibitedEnds'] = 0
    return s


def inhibited_segments(params: dict) -> list:
    """Segments an inhibitor failure can apply to."""
    return [i for i, seg in enumerate(as_stack(params)['segments'])
            if seg.get('inhibitedEnds', 0) and seg['type'] != 'EndBurner']


def simulate_faulted(params: dict, faults: dict = None, propellant_props: dict = None) -> dict:
    """Runs the design with `faults` applied. Returns time, thrust,
    pressure (numpy) and alerts."""
    faults = faults or {}
    stack = faulted_stack(params, faults)
    motor = build_stack_motor(
        stack, propellant_props,
        nozzle_efficiency=DESIGN_NOZZLE_EFFICIENCY * faults.get('nozzle_efficiency', 1.0),
        erosion_coeff=faults.get('throat_erosion', 0.0))
    scale = faults.get('burn_rate', 1.0)
    if scale != 1.0:
        tabs = [dict(t, a=t['a'] * scale) for t in motor.propellant.getProperty('tabs')]
        motor.propellant.setProperties({'tabs': tabs})
    if faults.get('erosive', 0.0) > 0:
        motor.config.setProperties({'maxMassFlux': 1e9})
        physics._install_erosive(motor, faults['erosive'], EROSIVE_ONSET)
    result = motor.runSimulation()
    ch = result.channels
    return {'time': np.array(ch['time'].getData(), dtype=float),
            'thrust': np.array(ch['force'].getData(), dtype=float),
            'pressure': np.array(ch['pressure'].getData(), dtype=float),
            'alerts': [a.description for a in getattr(result, 'alerts', [])]}
