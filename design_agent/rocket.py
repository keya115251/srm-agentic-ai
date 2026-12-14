"""
Rocket-first motor design: start from the rocket and what it has to do,
not from a thrust curve.

Inputs: the rocket (mass without propellant, body diameter, drag
coefficient, launch rail length) and its goals (target apogee, a ceiling on
peak acceleration, a minimum speed leaving the rail) plus the motor's
envelope (largest diameter and length, propellant). Every design in the
saved libraries (four grain types and every stack layout, end burners
included) is a candidate shape; for each, the size that reaches the target
apogee is found by bisection, exactly, since a shape scaled by s gives a
curve s times longer and s^2 stronger with s^3 the propellant
(simulator_bridge/scaling.py). Candidates that break a limit (acceleration,
rail speed, envelope, pressure, alerts, case structure) are dropped and the
rest ranked, lightest propellant first by default.

The flight model is 1D and vertical: thrust, gravity, and drag 0.5 rho v^2
Cd A with an ISA atmosphere; mass falls with propellant burned in
proportion to impulse delivered (constant specific impulse, as RASP-style
simulators assume). --dry-mass is the rocket without its motor. The motor
hardware (case, bulkhead, nozzle, bolts) is sized for each candidate from
its diameter, length and peak pressure by structural_tools/hardware.py,
with the case options of structural_tools/casing.py, so a high-pressure
motor carries its heavier case; --hardware-per-kg-propellant replaces that
with a flat estimate.

The picks are then made buildable (design_agent/buildable.py: snapped to
makeable sizes, grain diameter from --grain-diameters-mm if given,
re-simulated and re-sized to the apogee) and, for the best one, flown
--mc-runs times with random burn rate and size variation
(design_agent/robustness.py) for a spread on apogee and acceleration.

Also usable on its own: --motor-csv flies a given thrust curve.

Usage:
    python design_agent/rocket.py --dry-mass 4.0 --body-diameter-mm 98 --cd 0.45 \\
        --target-apogee 1000 --max-accel-g 15 --min-rail-speed 15 --rail-length 3 \\
        --max-motor-diameter-mm 75 --max-motor-length-mm 600
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from design_agent import match_curve as mc  # noqa: E402
from simulator_bridge.motor_class import DIAMETER_WINDOW, class_of  # noqa: E402
from simulator_bridge.propellants import (active_propellant, add_propellant_arg,  # noqa: E402
                                          apply_propellant_arg)
from simulator_bridge.scaling import scale_params  # noqa: E402
from structural_tools.casing import add_structural_args, case_spec_from_args  # noqa: E402
from surrogate.star_features import star_polygon  # noqa: E402
from structural_tools.casing import SCALED_DEFAULT_CASE  # noqa: E402
from structural_tools.hardware import size_hardware  # noqa: E402

G0 = 9.80665
N_SHAPE = 200


# ---------------------------------------------------------------- geometry

def _finocyl_port(core, n, w, l):
    return math.pi * core ** 2 / 4 + n * w * l


def propellant_volume(params: dict) -> float:
    """Initial propellant volume of a library design, m^3."""
    d = params['diameter']
    disk = math.pi * d * d / 4
    if 'segments' in params:
        v = 0.0
        for s in params['segments']:
            if s['type'] == 'EndBurner':
                port = 0.0
            elif s['type'] == 'BATES':
                port = math.pi * s['coreDiameter'] ** 2 / 4
            elif s['type'] == 'Finocyl':
                port = _finocyl_port(s['coreDiameter'], s['numFins'], s['finWidth'],
                                     s['finLength'])
            else:
                port = float(star_polygon(s['numPoints'], s['pointLength'], s['pointWidth'])[1])
            v += (disk - port) * s['length']
        return v
    if 'finocylLength' in params:
        fin = (disk - _finocyl_port(params['finocylCoreDiameter'], params['numFins'],
                                    params['finWidth'], params['finLength'])) * params['finocylLength']
        return fin + (disk - math.pi * params['batesCoreDiameter'] ** 2 / 4) * params['batesLength']
    if 'numFins' in params:
        port = _finocyl_port(params['coreDiameter'], params['numFins'], params['finWidth'],
                             params['finLength'])
    elif 'numPoints' in params:
        port = float(star_polygon(params['numPoints'], params['pointLength'],
                                  params['pointWidth'])[1])
    else:
        port = math.pi * params['coreDiameter'] ** 2 / 4
    return (disk - port) * params['length']


def grain_length(params: dict) -> float:
    if 'segments' in params:
        return sum(s['length'] for s in params['segments'])
    if 'finocylLength' in params:
        return params['finocylLength'] + params['batesLength']
    return params['length']


# ------------------------------------------------------------------ flight

def air_density(h):
    """ISA density, kg/m^3 (troposphere, then an exponential above 11 km)."""
    h = np.maximum(h, 0.0)
    tropo = 1.225 * np.power(np.maximum(1 - 2.25577e-5 * h, 0.0), 4.25588)
    strato = 0.36392 * np.exp(-(h - 11000) / 6341.6)
    return np.where(h < 11000, tropo, strato)


def fly(rocket: dict, burn_time, mean_thrust, shape, prop_mass, hardware_mass=None,
        dt=0.01, t_max=300.0):
    """Vectorized 1D flights for N motors at once. shape is N x N_SHAPE
    thrust/mean over [0, 1] of each burn. Returns dict of arrays: apogee
    (m), max_accel (m/s^2), rail_speed (m/s), max_speed, burnout_speed,
    time_to_apogee."""
    burn_time = np.atleast_1d(np.asarray(burn_time, float))
    mean_thrust = np.atleast_1d(np.asarray(mean_thrust, float))
    prop_mass = np.atleast_1d(np.asarray(prop_mass, float))
    shape = np.atleast_2d(shape)
    n = len(burn_time)
    area = math.pi * rocket['body_diameter'] ** 2 / 4
    cda = rocket['cd'] * area
    if hardware_mass is None:
        hardware = rocket.get('hardware_per_kg', 0.0) * prop_mass
    else:
        hardware = np.atleast_1d(np.asarray(hardware_mass, float))
    m0 = rocket['dry_mass'] + hardware + prop_mass
    total_impulse = burn_time * mean_thrust
    h = np.zeros(n)
    v = np.zeros(n)
    delivered = np.zeros(n)
    max_acc = np.zeros(n)
    max_v = np.zeros(n)
    rail_speed = np.full(n, np.nan)
    burnout_speed = np.full(n, np.nan)
    apogee = np.full(n, np.nan)
    t_apogee = np.full(n, np.nan)
    active = np.ones(n, bool)
    cols = np.arange(n)
    t = 0.0
    while active.any() and t < t_max:
        u = t / burn_time
        burning = u < 1
        x = np.clip(u, 0, 1) * (N_SHAPE - 1)
        i0 = np.minimum(x.astype(int), N_SHAPE - 2)
        frac = x - i0
        thrust = np.where(burning, mean_thrust * ((1 - frac) * shape[cols, i0]
                                                  + frac * shape[cols, i0 + 1]), 0.0)
        mass = m0 - prop_mass * np.minimum(delivered / total_impulse, 1.0)
        drag = 0.5 * air_density(h) * v * np.abs(v) * cda
        acc = (thrust - drag) / mass - G0
        on_rail = h < rocket['rail_length']
        acc = np.where(on_rail & (v <= 0) & (acc < 0), 0.0, acc)  # resting on the pad
        max_acc = np.where(active, np.maximum(max_acc, acc), max_acc)
        v_new = v + acc * dt
        h_new = h + (v + v_new) / 2 * dt
        left_rail = on_rail & (h_new >= rocket['rail_length']) & np.isnan(rail_speed)
        rail_speed = np.where(left_rail, v_new, rail_speed)
        burned_out = burning & (u + dt / burn_time >= 1) & np.isnan(burnout_speed)
        burnout_speed = np.where(burned_out, v_new, burnout_speed)
        peaked = active & ~burning & (v_new <= 0) & (h_new > 0)
        apogee = np.where(peaked, np.maximum(h, h_new), apogee)
        t_apogee = np.where(peaked, t + dt, t_apogee)
        active &= ~peaked
        # a motor too weak to leave the pad never flies
        stuck = active & ~burning & (h_new <= 0)
        apogee = np.where(stuck, 0.0, apogee)
        active &= ~stuck
        delivered += thrust * dt
        max_v = np.maximum(max_v, v_new)
        h, v = h_new, v_new
        t += dt
    return {'apogee': apogee, 'max_accel': max_acc, 'rail_speed': rail_speed,
            'max_speed': max_v, 'burnout_speed': burnout_speed,
            'time_to_apogee': t_apogee}


def shape_of(time, thrust):
    """(burn time, mean thrust, N_SHAPE thrust/mean samples) of a curve."""
    t, f = np.asarray(time, float), np.asarray(thrust, float)
    tb = t[-1]
    mean = np.trapezoid(f, t) / tb
    return tb, mean, np.interp(np.linspace(0, tb, N_SHAPE), t, f) / mean


# ------------------------------------------------------------------ design

def candidates(grains, use_stacks=True):
    out = []
    for g in grains:
        for e in mc._load_library(g, mc.current_propellant()):
            out.append((g, e))
    if use_stacks:
        for layout, entries in mc.load_stack_library().items():
            name = 'EndBurner' if layout == 'EndBurner' else 'Stack ' + layout
            out += [(name, e) for e in entries]
    return out


def design(rocket, goals, envelope, grains, use_stacks, max_pressure, case_spec, top=8):
    density = active_propellant()['density']
    case_spec = case_spec or SCALED_DEFAULT_CASE
    cands = candidates(grains, use_stacks)
    n = len(cands)
    d0 = np.array([e['params']['diameter'] for _, e in cands])
    l0 = np.array([grain_length(e['params']) for _, e in cands])
    v0 = np.array([propellant_volume(e['params']) for _, e in cands])
    tb0, mean0, shapes = zip(*(shape_of(e['time'], e['thrust']) for _, e in cands))
    tb0, mean0, shapes = np.array(tb0), np.array(mean0), np.array(shapes)
    ok_shape = np.array([mc.constraint_penalty(e['params'], e['alerts'], e['peak_pressure'],
                                               max_pressure, None) == 0 for _, e in cands])
    ok_shape &= np.isfinite(tb0) & (mean0 > 0) & (v0 > 0)

    d_lo, d_hi = envelope['diameter']
    s_lo = d_lo / d0
    s_hi = np.minimum(d_hi / d0, envelope['max_length'] / l0)
    ok = ok_shape & (s_hi > s_lo)

    p0 = np.array([e['peak_pressure'] for _, e in cands])

    def hardware(s, idx):
        if rocket.get('hardware_per_kg') is not None:
            return rocket['hardware_per_kg'] * density * v0[idx] * s ** 3
        return size_hardware(d0[idx] * s, l0[idx] * s, p0[idx], case_spec)['mass']

    def flights(s, idx):
        return fly(rocket, tb0[idx] * s, mean0[idx] * s * s, shapes[idx],
                   density * v0[idx] * s ** 3, hardware(s, idx))

    idx = np.flatnonzero(ok)
    top_apogee = flights(s_hi[idx], idx)['apogee']
    reach = top_apogee >= goals['apogee']
    idx = idx[reach]
    lo, hi = s_lo[idx].copy(), s_hi[idx].copy()
    for _ in range(16):  # bisection on log size for apogee = target
        mid = np.sqrt(lo * hi)
        a = flights(mid, idx)['apogee']
        high = a >= goals['apogee']
        hi = np.where(high, mid, hi)
        lo = np.where(high, lo, mid)
    s = hi
    f = flights(s, idx)
    prop = density * v0[idx] * s ** 3
    feasible = np.ones(len(idx), bool)
    if goals.get('max_accel_g'):
        feasible &= f['max_accel'] <= goals['max_accel_g'] * G0
    if goals.get('min_rail_speed'):
        feasible &= f['rail_speed'] >= goals['min_rail_speed']
    hw = hardware(s, idx)
    # lightest motor (propellant + hardware) first
    order = np.argsort(np.where(feasible, prop + hw, np.inf))
    picked, seen = [], set()
    for j in order:
        if not feasible[j] or len(picked) >= top:
            break
        name, e = cands[idx[j]]
        if name in seen:  # one per grain type / layout
            continue
        params = scale_params(e['params'], float(s[j]))
        if rocket.get('hardware_per_kg') is not None and case_spec is not None and \
                mc.constraint_penalty(params, e['alerts'], e['peak_pressure'], max_pressure,
                                      case_spec) > 0:
            continue  # flat hardware estimate: check the fixed case instead
        seen.add(name)
        impulse = float(tb0[idx[j]] * mean0[idx[j]] * s[j] ** 3)
        picked.append({
            'design': name, 'source': e['source'], 'params': params,
            'propellant_mass': float(prop[j]), 'hardware_mass': float(hw[j]),
            'motor_mass': float(prop[j] + hw[j]), 'impulse': impulse,
            'motor_class': class_of(impulse), 'burn_time': float(tb0[idx[j]] * s[j]),
            'avg_thrust': float(mean0[idx[j]] * s[j] ** 2),
            'grain_length': float(l0[idx[j]] * s[j]), 'peak_pressure': e['peak_pressure'],
            'apogee': float(f['apogee'][j]), 'max_accel_g': float(f['max_accel'][j] / G0),
            'rail_speed': float(f['rail_speed'][j]), 'max_speed': float(f['max_speed'][j]),
            'time': [t * float(s[j]) for t in e['time']],
            'thrust': [x * float(s[j]) ** 2 for x in e['thrust']]})
    stats = {'candidates': n, 'eligible_shapes': int(ok.sum()), 'reach_apogee': int(len(idx)),
             'meet_limits': int(feasible.sum())}
    return picked, stats


def space_for(name: str):
    from design_agent import stacks
    if name == 'EndBurner':
        return stacks.StackSpace(stacks.parse_layout('EndBurner'))
    if name.startswith(stacks.STACK_PREFIX):
        return stacks.StackSpace(stacks.parse_layout(name[len(stacks.STACK_PREFIX):]))
    return mc.GrainSpace(name)


def _flight_of(rocket, sim, params, case_spec):
    """Flies one simulated motor; returns (flight dict, prop mass, hardware)."""
    tb, mean, shape = shape_of(sim['time'], sim['thrust'])
    prop = active_propellant()['density'] * propellant_volume(params)
    if rocket.get('hardware_per_kg') is not None:
        hw = rocket['hardware_per_kg'] * prop
    else:
        hw = float(size_hardware(params['diameter'], grain_length(params), sim['peak_pressure'],
                                 case_spec)['mass'][0])
    f = {k: float(v[0]) for k, v in fly(rocket, tb, mean, shape, prop, hw).items()}
    return f, prop, hw


def _build_one(job):
    """Simulate a snapped design and fly it; stretch its grain lengths
    (snapping again each time) until it reaches the target apogee, up to 5
    simulations. Returns the flown design, or None."""
    from design_agent import buildable
    p, params, rocket, goals, build, case_spec, max_pressure = job
    space = space_for(p['design'])
    out = None
    for _ in range(5):
        sim = mc.simulate_entry((space, params, p['source'] + ' buildable'))
        if sim is None or mc.constraint_penalty(params, sim['alerts'], sim['peak_pressure'],
                                                max_pressure, None) > 0:
            break
        f, prop, hw = _flight_of(rocket, sim, params, case_spec)
        ok = ((not goals.get('max_accel_g') or f['max_accel'] <= goals['max_accel_g'] * G0)
              and (not goals.get('min_rail_speed') or f['rail_speed'] >= goals['min_rail_speed']))
        impulse = float(np.trapezoid(sim['thrust'], sim['time']))
        out = {**p, 'source': p['source'] + ' buildable', 'params': params, 'space': space,
               'propellant_mass': prop, 'hardware_mass': hw, 'motor_mass': prop + hw,
               'impulse': impulse, 'motor_class': class_of(impulse),
               'burn_time': sim['time'][-1], 'avg_thrust': impulse / sim['time'][-1],
               'grain_length': grain_length(params), 'peak_pressure': sim['peak_pressure'],
               'apogee': f['apogee'], 'max_accel_g': f['max_accel'] / G0,
               'rail_speed': f['rail_speed'], 'max_speed': f['max_speed'],
               'time': sim['time'], 'thrust': sim['thrust'], 'meets_limits': ok}
        miss = goals['apogee'] / max(f['apogee'], 1.0)
        if abs(miss - 1) < 0.015:
            break
        stretched = buildable._stretch_lengths(params, miss ** 0.8)
        new = buildable.snap(stretched, build)
        if new == params:
            break
        params = new
    return out


def finalize(picks, rocket, goals, build, n_build, mc_runs, tol, case_spec, max_pressure,
             pool, seed=0):
    """Buildable versions of the best n_build picks (re-simulated and
    flown), and error bands for the best of them."""
    from design_agent import buildable, robustness
    case_spec = case_spec or SCALED_DEFAULT_CASE
    built = []
    if build is not None:
        jobs = [(p, v, rocket, goals, build, case_spec, max_pressure)
                for p in picks[:n_build] for v in buildable.variants(p['params'], build)]
        built = [b for b in (pool.map(_build_one, jobs, chunksize=1) if pool
                             else map(_build_one, jobs)) if b is not None]
        # closest to the target apogee among those within the limits, per design
        best = {}
        for b in built:
            key = b['design']
            score = (not b['meets_limits'], abs(b['apogee'] - goals['apogee']))
            if key not in best or score < best[key][0]:
                best[key] = (score, b)
        built = sorted((v[1] for v in best.values()), key=lambda b: (not b['meets_limits'],
                                                                     b['motor_mass']))
    bands = None
    final = built[0] if built else dict(picks[0], space=space_for(picks[0]['design']))
    if mc_runs > 0:
        runs = robustness.monte_carlo(final['space'], final['params'], mc_runs, pool, tol, seed)
        flights = [_flight_of(rocket, r, r['params'], case_spec)[0] for r in runs]
        apo = [f['apogee'] for f in flights]
        acc = [f['max_accel'] / G0 for f in flights]
        rail = [f['rail_speed'] for f in flights]
        pct = lambda v: dict(zip(('p5', 'p50', 'p95'), np.percentile(v, [5, 50, 95])))  # noqa
        bands = {'motor': robustness.summarize(runs), 'apogee': pct(apo),
                 'max_accel_g': pct(acc), 'rail_speed': pct(rail),
                 'breaks_limit': float(np.mean([
                     (goals.get('max_accel_g') and a > goals['max_accel_g'])
                     or (goals.get('min_rail_speed') and r < goals['min_rail_speed'])
                     for a, r in zip(acc, rail)]))}
    return built, final, bands


def fmt_pick(p):
    return (f"{p['design']:<34} {p['motor_class']} {p['impulse']:7.0f} Ns  "
            f"{p['params']['diameter'] * 1000:5.1f} x {p['grain_length'] * 1000:5.0f} mm  "
            f"prop {p['propellant_mass']:.2f} + hardware {p['hardware_mass']:.2f} kg  "
            f"burn {p['burn_time']:.2f} s  "
            f"avg {p['avg_thrust']:.0f} N  apogee {p['apogee']:.0f} m  "
            f"max {p['max_accel_g']:.1f} g  rail {p['rail_speed']:.1f} m/s  "
            f"P {p['peak_pressure'] / 1e6:.2f} MPa")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--dry-mass', type=float, required=True,
                    help='rocket mass without the motor, kg')
    ap.add_argument('--body-diameter-mm', type=float, required=True)
    ap.add_argument('--cd', type=float, default=0.5, help='drag coefficient')
    ap.add_argument('--rail-length', type=float, default=3.0, help='launch rail length, m')
    ap.add_argument('--hardware-per-kg-propellant', type=float, default=None,
                    help='flat motor hardware estimate, kg per kg of propellant (default: '
                         'size the case, bulkhead and nozzle from each design\'s pressure)')
    ap.add_argument('--build-top', type=int, default=4,
                    help='best picks to make buildable versions of')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--motor-csv', default=None,
                    help='fly this thrust curve (time,thrust) instead of designing; needs '
                         '--propellant-mass')
    ap.add_argument('--propellant-mass', type=float, default=None)
    ap.add_argument('--target-apogee', type=float, default=None, help='m above the pad')
    ap.add_argument('--max-accel-g', type=float, default=None)
    ap.add_argument('--min-rail-speed', type=float, default=15.0, help='m/s')
    ap.add_argument('--max-motor-diameter-mm', type=float, default=None,
                    help='largest grain diameter (default: body diameter minus 10 mm)')
    ap.add_argument('--min-motor-diameter-mm', type=float, default=DIAMETER_WINDOW[0] * 1000)
    ap.add_argument('--max-motor-length-mm', type=float, default=1000.0,
                    help='longest total grain length')
    ap.add_argument('--grains', nargs='+', default=['BATES', 'Finocyl', 'Hybrid', 'Star'])
    ap.add_argument('--no-stacks', action='store_true')
    ap.add_argument('--max-pressure', type=float, default=None, help='Pa')
    ap.add_argument('--top', type=int, default=8)
    ap.add_argument('--save-json', default=None)
    ap.add_argument('--plot', default=None)
    add_propellant_arg(ap)
    add_structural_args(ap)
    from design_agent import buildable, robustness
    buildable.add_build_args(ap)
    robustness.add_robustness_args(ap)
    args = ap.parse_args()
    apply_propellant_arg(args)
    rocket = {'dry_mass': args.dry_mass, 'body_diameter': args.body_diameter_mm / 1000,
              'cd': args.cd, 'rail_length': args.rail_length,
              'hardware_per_kg': args.hardware_per_kg_propellant}

    if args.motor_csv:
        if args.propellant_mass is None:
            ap.error('--motor-csv needs --propellant-mass')
        t, f = mc.read_target(args.motor_csv)
        tb, mean, shape = shape_of(t, f)
        r = {k: float(v[0]) for k, v in fly(rocket, tb, mean, shape, args.propellant_mass).items()}
        print(json.dumps(r, indent=1))
        return

    if args.target_apogee is None:
        ap.error('give --target-apogee (or --motor-csv to fly a given motor)')
    max_d = (args.max_motor_diameter_mm or args.body_diameter_mm - 10) / 1000
    envelope = {'diameter': (args.min_motor_diameter_mm / 1000, max_d),
                'max_length': args.max_motor_length_mm / 1000}
    goals = {'apogee': args.target_apogee, 'max_accel_g': args.max_accel_g,
             'min_rail_speed': args.min_rail_speed}
    hw_note = (f"{args.hardware_per_kg_propellant} kg hardware per kg propellant"
               if args.hardware_per_kg_propellant is not None
               else "motor hardware sized from each design's pressure")
    print(f"Propellant {mc.current_propellant()}; rocket {args.dry_mass} kg without motor "
          f"({hw_note}), {args.body_diameter_mm:.0f} mm, Cd {args.cd}, rail {args.rail_length} m")
    print(f"Goal: apogee {args.target_apogee:.0f} m"
          + (f", max {args.max_accel_g} g" if args.max_accel_g else '')
          + f", rail exit >= {args.min_rail_speed} m/s; motor <= {max_d * 1000:.0f} mm "
            f"diameter, <= {args.max_motor_length_mm:.0f} mm grain length")
    t0 = time.time()
    picks, stats = design(rocket, goals, envelope, args.grains, not args.no_stacks,
                          args.max_pressure, case_spec_from_args(args), args.top)
    print(f"{stats['candidates']} library shapes, {stats['eligible_shapes']} fit and pass "
          f"checks, {stats['reach_apogee']} can reach the apogee, {stats['meet_limits']} also "
          f"meet the limits ({time.time() - t0:.0f}s)")
    if not picks:
        print("No design meets every goal. Loosen a limit (motor size, max g, rail speed) "
              "or lower the apogee.")
        return
    print("\nLightest motor (propellant + hardware) per grain type / stack layout:")
    for p in picks:
        print('  ' + fmt_pick(p))

    from multiprocessing import Pool
    from design_agent import buildable, robustness
    build = buildable.build_spec_from_args(args)
    with Pool() as pool:
        built, final, bands = finalize(
            picks, rocket, goals, build, args.build_top, args.mc_runs,
            robustness.tolerances_from_args(args), case_spec_from_args(args),
            args.max_pressure, pool, args.seed)
    if build is not None:
        print("\nBuildable versions (sizes snapped to makeable values, re-simulated, flown):")
        for b in built:
            print('  ' + fmt_pick(b) + ('' if b['meets_limits'] else '  (BREAKS A LIMIT)'))
    if bands:
        print(f"\nError bands for {final['design']} ({args.mc_runs} runs, burn rate and size "
              f"variation): apogee {bands['apogee']['p50']:.0f} m (90% within "
              f"{bands['apogee']['p5']:.0f}-{bands['apogee']['p95']:.0f}), max "
              f"{bands['max_accel_g']['p50']:.1f} g ({bands['max_accel_g']['p5']:.1f}-"
              f"{bands['max_accel_g']['p95']:.1f}), rail exit {bands['rail_speed']['p50']:.1f} m/s "
              f"({bands['rail_speed']['p5']:.1f}-{bands['rail_speed']['p95']:.1f}); "
              f"{100 * bands['breaks_limit']:.0f}% break a limit")
        print('  motor: ' + robustness.describe(bands['motor']))
    if args.save_json:
        strip = lambda d: {k: v for k, v in d.items() if k != 'space'}  # noqa: E731
        with open(args.save_json, 'w') as fh:
            json.dump({'rocket': rocket, 'goals': goals, 'picks': picks,
                       'buildable': [strip(b) for b in built],
                       'error_bands': bands and {k: (v if k != 'motor' else {
                           kk: (vv.tolist() if hasattr(vv, 'tolist') else vv)
                           for kk, vv in v.items()}) for k, v in bands.items()}},
                      fh, default=float)
    if args.plot:
        plot(picks, rocket, args.plot)


def plot(picks, rocket, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    for p in picks[:6]:
        ax.plot(p['time'], p['thrust'], label=f"{p['design']}: {p['impulse']:.0f} Ns, "
                                               f"{p['propellant_mass']:.2f} kg, "
                                               f"{p['max_accel_g']:.1f} g")
    ax.set_xlabel('time (s)')
    ax.set_ylabel('thrust (N)')
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    ax.set_title('Motors that reach the target apogee')
    fig.tight_layout()
    fig.savefig(path, dpi=120)


if __name__ == '__main__':
    main()
