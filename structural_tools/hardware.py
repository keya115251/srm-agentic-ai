"""
Motor hardware sized from the design instead of guessed: the thinnest case
wall and forward bulkhead that pass structural_tools/casing.py's checks at
the design's peak chamber pressure, and the mass of the case, closures,
nozzle and bolts that follows. Rocket mode (design_agent/rocket.py) uses it
for every candidate motor, so a high-pressure design pays for its heavier
case.

Vectorized over designs (numpy arrays of grain diameter, grain length and
peak pressure). The wall is the smallest that passes, for its safety factors:
von Mises (Lame) at the bore, Barlow burst, and the bolt row's bearing,
tear-out and net tension; then at least --min-wall-mm and rounded up to
0.25 mm. The bulkhead is the flat-plate bending thickness. Bolt size, count
and edge distance come from the CaseSpec (scaled with the diameter as
casing.py does); bolt shear does not depend on the wall, so a pattern that
fails it is reported by casing.check_structure, not fixed here.

Masses (estimates, for the flight model; replace with the mech team's
weighed parts when known):
  case tube   length = grain length + 2 x (bulkhead + 2 bolt edge distances)
  bulkhead    a disc of the case bore, at the bulkhead thickness
  nozzle      NOZZLE_BULKHEAD_RATIO x the bulkhead (aft closure plus
              nozzle body)
  bolts       2 closures x n bolts, shank through the wall plus 10 mm
"""
import math

import numpy as np

from structural_tools.casing import (BEARING_YIELD_RATIO, SHEAR_YIELD_RATIO, CaseSpec,
                                     SCALED_DEFAULT_CASE)

NOZZLE_BULKHEAD_RATIO = 2.0
MIN_WALL = 1.5e-3
WALL_STEP = 0.25e-3


def _bolts(spec: CaseSpec, d):
    k = d / spec.reference_diameter if spec.reference_diameter else np.ones_like(d)
    return spec.bolt_diameter * k, spec.bolt_edge_distance * k


def wall_passes(t, r_i, p, spec: CaseSpec, d):
    case = spec.case_material
    sf_y, sf_u = spec.safety_factor_yield, spec.safety_factor_ultimate
    r_o = r_i + t
    den = r_o ** 2 - r_i ** 2
    hoop = p * (r_o ** 2 + r_i ** 2) / den
    radial = -p
    axial = p * r_i ** 2 / den
    vm = np.sqrt(0.5 * ((hoop - radial) ** 2 + (radial - axial) ** 2 + (axial - hoop) ** 2))
    ok = vm <= case.yield_strength / sf_y
    ok &= 2 * t * case.ultimate_strength / (2 * r_o) >= p * sf_u
    force = p * math.pi * r_i ** 2
    n = spec.n_bolts
    db, e = _bolts(spec, d)
    ok &= force / (n * db * t) <= BEARING_YIELD_RATIO * case.yield_strength / sf_y
    ok &= force / (n * 2 * e * t) <= SHEAR_YIELD_RATIO * case.yield_strength / sf_y
    net = math.pi * den - n * db * t
    ok &= (net > 0) & (force / np.maximum(net, 1e-12) <= case.yield_strength / sf_y)
    return ok


def size_hardware(diameter, grain_length, peak_pressure, spec: CaseSpec = SCALED_DEFAULT_CASE,
                  min_wall=MIN_WALL) -> dict:
    """Arrays: wall, bulkhead (m) and mass (kg) with its parts."""
    d = np.atleast_1d(np.asarray(diameter, float))
    L = np.atleast_1d(np.asarray(grain_length, float))
    p = np.maximum(np.atleast_1d(np.asarray(peak_pressure, float)), 1.0)
    d, L, p = np.broadcast_arrays(d, L, p)
    k = d / spec.reference_diameter if spec.reference_diameter else np.ones_like(d)
    r_i = d / 2 + spec.liner_thickness * k
    lo, hi = np.full_like(d, 1e-5), d.copy()
    for _ in range(50):
        mid = (lo + hi) / 2
        good = wall_passes(mid, r_i, p, spec, d)
        hi, lo = np.where(good, mid, hi), np.where(good, lo, mid)
    wall = np.ceil(np.maximum(hi, min_wall) / WALL_STEP - 1e-9) * WALL_STEP
    closure = spec.closure_material
    c = (3 * (3 + closure.poisson) / 8 if spec.bulkhead_edge == 'simply_supported' else 0.75)
    bulkhead = r_i * np.sqrt(c * p / (closure.yield_strength / spec.safety_factor_yield))
    bulkhead = np.ceil(np.maximum(bulkhead, 2e-3) / WALL_STEP - 1e-9) * WALL_STEP
    db, e = _bolts(spec, d)
    case_length = L + 2 * (bulkhead + 2 * e)
    rho_c = spec.case_material.density
    tube = rho_c * math.pi * ((r_i + wall) ** 2 - r_i ** 2) * case_length
    bulk = closure.density * math.pi * r_i ** 2 * bulkhead
    nozzle = NOZZLE_BULKHEAD_RATIO * bulk
    bolts = 2 * spec.n_bolts * spec.bolt_material.density * math.pi * db ** 2 / 4 * (wall + 0.01)
    return {'wall': wall, 'bulkhead': bulkhead, 'case_length': case_length,
            'case_mass': tube, 'bulkhead_mass': bulk, 'nozzle_mass': nozzle,
            'bolt_mass': bolts, 'mass': tube + bulk + nozzle + bolts}
