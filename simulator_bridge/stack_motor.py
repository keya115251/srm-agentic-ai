"""
Headless wrapper around openMotor's motorlib for a mixed grain stack: one
motor made of any number of grain segments of different types (BATES,
Finocyl, Star) stacked head end to nozzle end in one case, sharing one outer
diameter, one chamber and one nozzle. Same curve-dict-out contract as the
single-grain wrappers, so the curve matcher can score it the same way.

The existing BATES + Finocyl "hybrid" (hybrid_motor.py) is one fixed stack,
[Finocyl, BATES]; a stack generalizes it to any order and any mix, e.g.
[Star, BATES, BATES] or [Finocyl, Star, BATES]. The segments do not
superpose: they share chamber pressure, so each segment's burn rate depends
on the burning area of all of them, and every aft segment's port carries the
mass flow of every segment ahead of it. That is why a stack has to be
simulated as one motor rather than built from single-grain curves.

Stack params:
    {
      'diameter': 0.083,            # grain OD shared by every segment, m
      'throat': 0.016, 'exit': 0.03, # nozzle, m
      'segments': [                 # head end first (motorlib's order)
        {'type': 'Finocyl', 'length': 0.07, 'coreDiameter': 0.03,
         'numFins': 6, 'finWidth': 0.006, 'finLength': 0.012},
        {'type': 'Star', 'length': 0.07, 'numPoints': 5,
         'pointLength': 0.03, 'pointWidth': 0.02},
        {'type': 'BATES', 'length': 0.10, 'coreDiameter': 0.04},
      ],
    }

Per-segment keys are the same as the single-grain wrappers' params (minus
the shared diameter/throat/exit), plus an optional 'inhibitedEnds': the
number of the segment's ends that do not burn (0, 1 = head end, 2 = both;
default 0).
"""
from typing import List, TypedDict

import motorlib.grains
import motorlib.motor
import motorlib.propellant

from simulator_bridge.propellants import active_propellant
from simulator_bridge import physics
from simulator_bridge.common import INHIBITED_ENDS, motor_config_for

# Segment type -> (motorlib grain type name, the segment keys it needs).
SEGMENT_TYPES = {
    'BATES': ('BATES', ('length', 'coreDiameter')),
    'Finocyl': ('Finocyl', ('length', 'coreDiameter', 'numFins', 'finWidth', 'finLength')),
    'Star': ('Star Grain', ('length', 'numPoints', 'pointLength', 'pointWidth')),
    # A solid cylinder burning only on its aft face: constant burning area, so
    # long, flat (neutral) burns. It has no port, so it must be the head-end
    # segment; motorlib cannot simulate one with grains ahead of it.
    'EndBurner': ('End Burner', ('length',)),
}


class SimSummary(TypedDict):
    success: bool
    alerts: List[str]
    burn_time: float
    peak_thrust: float
    total_impulse: float
    peak_pressure: float
    peak_kn: float
    time: List[float]
    thrust: List[float]
    pressure: List[float]
    kn: List[float]


def layout_name(params: dict) -> str:
    """'Finocyl-Star-BATES' for a stack, head end first."""
    return '-'.join(s['type'] for s in params['segments'])


def total_length(params: dict) -> float:
    return sum(s['length'] for s in params['segments'])


def build_grain(segment: dict, diameter: float, inverted_fins: bool = False):
    try:
        type_name, keys = SEGMENT_TYPES[segment['type']]
    except KeyError:
        raise ValueError(f"unknown segment type {segment.get('type')!r}; "
                         f"use one of {list(SEGMENT_TYPES)}") from None
    grain = motorlib.grains.grainTypes[type_name]()
    props = {'diameter': diameter,
             'inhibitedEnds': INHIBITED_ENDS[int(segment.get('inhibitedEnds', 0))],
             **{k: segment[k] for k in keys}}
    if segment['type'] == 'Finocyl':
        props['invertedFins'] = inverted_fins
    grain.setProperties(props)
    return grain


def build_stack_motor(params: dict, propellant_props: dict = None,
                      inverted_fins: bool = False, nozzle_efficiency: float = 0.94,
                      div_angle: float = 15, conv_angle: float = 30,
                      throat_length: float = 0.0, erosion_coeff: float = 0.0,
                      slag_coeff: float = 0.0):
    """The motorlib Motor for a stack, ready to simulate (optional physics
    applied). run_stack_sim() runs it; design_agent/explain.py keeps it to
    read per-segment burning areas afterwards."""
    if not params.get('segments'):
        raise ValueError('a stack needs at least one segment')
    if any(s['type'] == 'EndBurner' for s in params['segments'][1:]):
        raise ValueError('an EndBurner segment can only be the head-end (first) segment')
    motor = motorlib.motor.Motor()
    for segment in params['segments']:
        motor.grains.append(build_grain(segment, params['diameter'], inverted_fins))

    motor.nozzle.setProperties({
        'throat': params['throat'],
        'exit': params['exit'],
        'efficiency': nozzle_efficiency,
        'divAngle': div_angle,
        'convAngle': conv_angle,
        'throatLength': throat_length,
        'erosionCoeff': erosion_coeff,
        'slagCoeff': slag_coeff,
    })

    motor.propellant = motorlib.propellant.Propellant()
    motor.propellant.setProperties(propellant_props or active_propellant())
    # Without this, config thresholds default to 0 and every simulation
    # trips every alert regardless of geometry (see common.py).
    motor.config.setProperties(motor_config_for(params['diameter']))

    physics.apply(motor)  # optional erosive burning, throat erosion
    return motor


def run_stack_sim(params: dict, propellant_props: dict = None,
                  inverted_fins: bool = False, nozzle_efficiency: float = 0.94,
                  div_angle: float = 15, conv_angle: float = 30,
                  throat_length: float = 0.0, erosion_coeff: float = 0.0,
                  slag_coeff: float = 0.0) -> SimSummary:
    """Builds the stacked motor from `params` and runs a full headless
    simulation. Returns the same summary dict as run_bates_sim().

    throat_length, erosion_coeff and slag_coeff default to 0 (idealized,
    non-eroding, zero-length throat); see bates_motor.run_bates_sim()."""
    motor = build_stack_motor(params, propellant_props, inverted_fins, nozzle_efficiency,
                              div_angle, conv_angle, throat_length, erosion_coeff,
                              slag_coeff)
    result = motor.runSimulation()
    channels = result.channels
    time = list(channels['time'].getData())
    thrust = list(channels['force'].getData())
    pressure = list(channels['pressure'].getData())
    kn = list(channels['kn'].getData())
    impulse = sum((thrust[i] + thrust[i - 1]) / 2 * (time[i] - time[i - 1])
                  for i in range(1, len(time)))

    return SimSummary(
        success=bool(getattr(result, 'success', True)),
        alerts=[a.description for a in getattr(result, 'alerts', [])],
        burn_time=time[-1] if time else 0.0,
        peak_thrust=max(thrust) if thrust else 0.0,
        total_impulse=impulse,
        peak_pressure=max(pressure) if pressure else 0.0,
        peak_kn=max(kn) if kn else 0.0,
        time=time, thrust=thrust, pressure=pressure, kn=kn,
    )


if __name__ == '__main__':
    demo = {
        'diameter': 0.083058, 'throat': 0.017, 'exit': 0.03,
        'segments': [
            {'type': 'Finocyl', 'length': 0.06, 'coreDiameter': 0.03,
             'numFins': 6, 'finWidth': 0.006, 'finLength': 0.012},
            {'type': 'Star', 'length': 0.07, 'numPoints': 5,
             'pointLength': 0.03, 'pointWidth': 0.02},
            {'type': 'BATES', 'length': 0.09, 'coreDiameter': 0.045},
        ],
    }
    s = run_stack_sim(demo)
    print(f"Stack {layout_name(demo)}, {total_length(demo) * 1000:.0f} mm")
    print(f"Burn time: {s['burn_time']:.3f} s")
    print(f"Peak thrust: {s['peak_thrust']:.2f} N")
    print(f"Total impulse: {s['total_impulse']:.2f} Ns")
    print(f"Peak Pc: {s['peak_pressure']:.0f} Pa")
    print(f"Alerts: {s['alerts']}")
