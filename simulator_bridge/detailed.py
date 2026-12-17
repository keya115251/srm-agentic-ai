"""
One simulation with everything the explanation layer needs, read straight
from motorlib: the usual curves plus, for every grain segment and every
time step, its regression, web left, burning area (split into core and end
faces), port area and mass flux.

Any design the tools produce (a single BATES, Finocyl or Star grain, the
Finocyl + BATES hybrid, an end burner or a mixed stack) is first written as
a stack (as_stack()), since a single grain is a one-segment stack. The
stack wrapper builds exactly the motor the single-grain wrappers build, so
the curves are identical (test/test_explain.py checks this for every grain
type).

    from simulator_bridge.detailed import simulate_detailed
    d = simulate_detailed(params)
    d['time'], d['thrust'], d['kn'], d['seg_area']  # seg_area: steps x segments, m^2

Nothing here is fitted or predicted: every number is motorlib's own.
"""
import copy

import numpy as np

from simulator_bridge.stack_motor import build_stack_motor


def grain_kind(params: dict) -> str:
    """'Stack', 'Hybrid', 'Finocyl', 'Star' or 'BATES' from a params dict."""
    if 'segments' in params:
        return 'Stack'
    if 'finocylLength' in params:
        return 'Hybrid'
    if 'numFins' in params:
        return 'Finocyl'
    if 'numPoints' in params:
        return 'Star'
    if 'coreDiameter' in params:
        return 'BATES'
    raise ValueError(f'cannot tell the grain type of {sorted(params)}')


def as_stack(params: dict) -> dict:
    """The same design as stack params (simulator_bridge/stack_motor.py)."""
    kind = grain_kind(params)
    if kind == 'Stack':
        return copy.deepcopy(params)
    shared = {k: params[k] for k in ('diameter', 'throat', 'exit')}
    if kind == 'Hybrid':
        return {**shared, 'segments': [
            {'type': 'Finocyl', 'length': params['finocylLength'],
             'coreDiameter': params['finocylCoreDiameter'], 'numFins': params['numFins'],
             'finWidth': params['finWidth'], 'finLength': params['finLength'],
             'inhibitedEnds': 0},
            {'type': 'BATES', 'length': params['batesLength'],
             'coreDiameter': params['batesCoreDiameter'], 'inhibitedEnds': 0}]}
    keys = {'BATES': ('length', 'coreDiameter'),
            'Finocyl': ('length', 'coreDiameter', 'numFins', 'finWidth', 'finLength'),
            'Star': ('length', 'numPoints', 'pointLength', 'pointWidth')}[kind]
    seg = {'type': kind, **{k: params[k] for k in keys},
           'inhibitedEnds': int(params.get('inhibitedEnds', 0))}
    return {**shared, 'segments': [seg]}


def segment_labels(stack: dict) -> list:
    """'Finocyl (segment 1, head end)' style names, head end first."""
    segs = stack['segments']
    if len(segs) == 1:
        return [f"{segs[0]['type']} grain"]
    out = []
    for i, s in enumerate(segs):
        where = ' head end' if i == 0 else (' nozzle end' if i == len(segs) - 1 else '')
        out.append(f"{s['type']} (segment {i + 1}{',' if where else ''}{where})")
    return out


def simulate_detailed(params: dict, propellant_props: dict = None) -> dict:
    """Runs the design once and returns its curves and per-segment state.
    Arrays are numpy; per-segment ones are (steps, segments)."""
    stack = as_stack(params)
    motor = build_stack_motor(stack, propellant_props)
    result = motor.runSimulation()
    ch = result.channels
    time = np.array(ch['time'].getData(), dtype=float)
    reg = np.array(ch['regression'].getData(), dtype=float)
    n_seg = len(motor.grains)
    area = np.zeros((len(time), n_seg))
    core = np.zeros_like(area)
    port = np.full_like(area, np.nan)
    perim = np.zeros_like(area)
    length = np.zeros_like(area)
    for j, g in enumerate(motor.grains):
        for i, r in enumerate(reg[:, j]):
            if g.getWebLeft(r) <= motor.config.getProperty('burnoutWebThres'):
                continue  # burned out: motorlib stops counting its area
            area[i, j] = g.getSurfaceAreaAtRegression(r)
            if hasattr(g, 'getCoreSurfaceArea'):
                core[i, j] = g.getCoreSurfaceArea(r)
                perim[i, j] = g.getCorePerimeter(r)
                length[i, j] = g.getRegressedLength(r)
            pa = g.getPortArea(r)
            port[i, j] = np.nan if pa is None else pa
    web = np.array(ch['web'].getData(), dtype=float)
    burnout = []
    thres = motor.config.getProperty('burnoutWebThres')
    for j in range(n_seg):
        gone = np.nonzero(web[:, j] <= thres)[0]
        burnout.append(float(time[gone[0]]) if len(gone) else None)
    throat_area = np.pi / 4 * stack['throat'] ** 2
    return {
        'params': params, 'stack': stack, 'kind': grain_kind(params),
        'labels': segment_labels(stack),
        'alerts': [a.description for a in getattr(result, 'alerts', [])],
        'time': time,
        'thrust': np.array(ch['force'].getData(), dtype=float),
        'pressure': np.array(ch['pressure'].getData(), dtype=float),
        'kn': np.array(ch['kn'].getData(), dtype=float),
        'regression': reg, 'web': web,
        'seg_area': area, 'seg_core_area': core, 'seg_face_area': area - core,
        'seg_port_area': port,
        'seg_core_perimeter': perim, 'seg_core_length': length,
        'seg_mass_flux': np.array(ch['massFlux'].getData(), dtype=float),
        'seg_burnout_time': burnout,
        'throat_area': throat_area,
        'propellant': {'name': motor.propellant.getProperty('name'),
                       'tabs': [{k: t[k] for k in ('minPressure', 'maxPressure', 'n', 'a')}
                                for t in motor.propellant.getProperty('tabs')]},
        'config': {k: motor.config.getProperty(k)
                   for k in ('maxPressure', 'maxMassFlux', 'minPortThroat', 'burnoutWebThres')},
    }
