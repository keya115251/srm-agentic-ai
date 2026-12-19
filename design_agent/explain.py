"""
Explanations for a motor design, grounded in the simulator.

Every statement this module makes is computed from openMotor (motorlib)
runs of the design itself or of small, named changes to it. Nothing is
read off a surrogate, and nothing is written by a language model: each
sentence is a template filled from a fact that is also saved in facts.json,
so every claim in a report can be traced to the numbers behind it.

Four parts, each usable on its own:

  anatomy(detail)          Why the curve has its shape. The thrust curve is
                           split into rising, level and falling phases, and
                           each phase is tied to what motorlib's state shows:
                           Kn (burning area / throat area), chamber pressure,
                           and which segment's core or end faces gained or
                           lost burning area, plus events such as a segment
                           burning out or a finocyl's fins burning through.
  drivers(params, ...)     What drives it. Every dimension is moved by
                           +/-5% (integers by one step) and the design is
                           re-simulated; parameters are ranked by how much
                           they move impulse, peak thrust, burn time, peak
                           pressure and, with a target, the match error.
  why_this(results, ...)   Why this design and not the others: score terms
                           side by side and the part of the burn where each
                           runner-up loses, from match_curve.py's
                           --save-json output.
  why_not_better(...)      Why the match is not closer: where the remaining
                           error sits, how close the design is to each
                           limit, and counterfactual searches that each lift
                           one limit (pressure and case strength, motorlib's
                           port/throat and mass flux alerts, the search
                           envelope) against a control search with all
                           limits in place. A limit counts as binding only
                           if lifting it beats the control.

Usage:
    # explain the best design of a match_curve.py run
    python design_agent/match_curve.py --target-csv t.csv --save-json run.json
    python design_agent/explain.py --results-json run.json --target-csv t.csv \\
        --out-dir docs/explain/k950

    # explain any design, with or without a target
    python design_agent/explain.py --params-json '{"diameter": 0.08, ...}' --out-dir out/

    # or in one go
    python design_agent/match_curve.py --target-csv t.csv --explain out/

Writes report.md (plain-language explanation), facts.json (every number
behind it) and explain.png (curve, per-segment burning area, drivers).
"""
import argparse
import dataclasses
import json
import math
import multiprocessing
import os
import sys
import warnings

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from design_agent.curve_matching import burn_window, resample_to_grid, thrust_match
from simulator_bridge.detailed import as_stack, grain_kind, segment_labels, simulate_detailed
from simulator_bridge.stack_motor import run_stack_sim

warnings.filterwarnings('ignore', category=RuntimeWarning)

AREA_PARTS = ('perimeter_cm2', 'length_cm2', 'faces_cm2', 'burnout_cm2')
REL_STEP = 0.05          # relative move per dimension in drivers()
PHASE_BAND = 0.15        # |slope| below this (fraction of mean thrust per burn time) is level
MIN_PHASE_FRAC = 0.08    # phases shorter than this fraction of the burn are merged
MIN_PHASE_CHANGE = 0.05  # a phase changing thrust by less than this share of the mean is level
CONTRIB_SHARE = 0.15     # a segment is named in a phase if it carries this share of the area change
BINDING_GAIN = 0.005     # a lifted limit must beat the control search by this much error
OUTPUTS = ('total_impulse', 'peak_thrust', 'burn_time', 'avg_thrust', 'peak_pressure')
OUTPUT_NAMES = {'total_impulse': 'impulse', 'peak_thrust': 'peak thrust',
                'burn_time': 'burn time', 'avg_thrust': 'average thrust',
                'peak_pressure': 'peak pressure', 'match_error': 'match error'}
KEY_NAMES = {'diameter': 'grain diameter', 'throat': 'throat diameter',
             'exit': 'nozzle exit diameter', 'length': 'length',
             'coreDiameter': 'core diameter', 'numFins': 'number of fins',
             'finWidth': 'fin width', 'finLength': 'fin length',
             'numPoints': 'number of star points', 'pointLength': 'star point length',
             'pointWidth': 'star point width', 'inhibitedEnds': 'inhibited ends'}
INTEGER_KEYS = {'numFins': (2, 12), 'numPoints': (3, 12), 'inhibitedEnds': (0, 2)}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _pct(x: float) -> str:
    return f"{x:+.0%}" if abs(x) >= 0.095 else f"{x:+.1%}"


def _smooth(y: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return y
    k = np.ones(n) / n
    pad = np.pad(y, (n // 2, n - 1 - n // 2), mode='edge')
    return np.convolve(pad, k, mode='valid')


def _uniform(t, y, dt=None):
    t, y = np.asarray(t, float), np.asarray(y, float)
    dt = dt or max((t[-1] - t[0]) / 400, 1e-4)
    grid = np.arange(t[0], t[-1] + dt / 2, dt)
    return grid, np.interp(grid, t, y)


def summary_of(time, thrust, pressure=None) -> dict:
    """Impulse, peak, burn time (5%-of-peak rule, as match scoring) and
    average thrust of one curve."""
    t, f = np.asarray(time, float), np.asarray(thrust, float)
    i = float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(t)))
    t0, t1 = burn_window(t, f)
    tb = t1 - t0
    out = {'total_impulse': i, 'peak_thrust': float(f.max()), 'burn_time': tb,
           'avg_thrust': i / tb if tb > 0 else 0.0}
    if pressure is not None:
        out['peak_pressure'] = float(np.max(pressure))
    return out


# --------------------------------------------------------------------------
# 1. Curve anatomy
# --------------------------------------------------------------------------

def phases(time, thrust, band=PHASE_BAND, min_frac=MIN_PHASE_FRAC) -> list:
    """Splits a thrust curve's burn (5%-of-peak window) into rising, level
    and falling phases: [{'t0', 't1', 'trend'}]. The slope is measured as
    the change in thrust per burn time, as a fraction of the mean thrust,
    after light smoothing; runs shorter than min_frac of the burn are
    merged into the neighbour they are closest to in slope."""
    t0, t1 = burn_window(time, thrust)
    if t1 <= t0:
        return []
    grid, f = _uniform(time, thrust)
    keep = (grid >= t0) & (grid <= t1)
    grid, f = grid[keep], f[keep]
    if len(grid) < 4:
        return [{'t0': t0, 't1': t1, 'trend': 'level'}]
    tb = t1 - t0
    f = _smooth(f, max(1, int(len(f) * 0.03)))
    slope = np.gradient(f, grid) * tb / max(f.mean(), 1e-9)
    label = np.where(slope > band, 1, np.where(slope < -band, -1, 0))
    runs = []  # [start index, end index, label]
    for i, l in enumerate(label):
        if runs and runs[-1][2] == l:
            runs[-1][1] = i
        else:
            runs.append([i, i, l])

    def dur(r):
        return grid[r[1]] - grid[r[0]]
    while len(runs) > 1:
        short = min(range(len(runs)), key=lambda k: dur(runs[k]))
        if dur(runs[short]) >= min_frac * tb:
            break
        r = runs[short]
        mean_slope = slope[r[0]:r[1] + 1].mean()
        neighbours = [k for k in (short - 1, short + 1) if 0 <= k < len(runs)]
        into = min(neighbours, key=lambda k: abs(runs[k][2] - mean_slope))
        a, b = sorted((short, into))
        runs[a] = [runs[a][0], runs[b][1], runs[into][2]]
        del runs[b]
        # neighbours with the same label after a merge become one
        k = 0
        while k < len(runs) - 1:
            if runs[k][2] == runs[k + 1][2]:
                runs[k][1] = runs[k + 1][1]
                del runs[k + 1]
            else:
                k += 1
    # A run whose thrust changes by less than MIN_PHASE_CHANGE of the mean
    # is level whatever its slope; then neighbours with one label join.
    for r in runs:
        if abs(f[r[1]] - f[r[0]]) < MIN_PHASE_CHANGE * f.mean():
            r[2] = 0
    k = 0
    while k < len(runs) - 1:
        if runs[k][2] == runs[k + 1][2]:
            runs[k][1] = runs[k + 1][1]
            del runs[k + 1]
        else:
            k += 1
    names = {1: 'rising', 0: 'level', -1: 'falling'}
    out = [{'t0': float(grid[r[0]]), 't1': float(grid[r[1]]), 'trend': names[r[2]]}
           for r in runs]
    for a, b in zip(out, out[1:]):  # close the gaps between runs
        a['t1'] = b['t0']
    out[0]['t0'], out[-1]['t1'] = t0, t1
    return out


def _at(t, y, x):
    return float(np.interp(x, t, y))


def _events(d: dict) -> list:
    """Segment burnouts and finocyl fin burn-through, from motorlib's state."""
    t, out = d['time'], []
    for j, seg in enumerate(d['stack']['segments']):
        label = d['labels'][j]
        if seg['type'] == 'Finocyl':
            # A fin burns from both sides, so it is gone once the surface
            # has regressed half the fin width.
            half = seg['finWidth'] / 2
            hit = np.nonzero(d['regression'][:, j] >= half)[0]
            if len(hit) and t[hit[0]] < t[-1] * 0.98:
                out.append({'time': float(t[hit[0]]), 'segment': j, 'kind': 'fins_gone',
                            'text': f"the fins of the {label} have burned through "
                                    f"(regression reaches half the fin width, "
                                    f"{half * 1000:.1f} mm)"})
        area = d['seg_area'][:, j]
        lit = np.nonzero(area > 0)[0]
        if len(lit) and lit[-1] < len(t) - 2:
            k = lit[-1]
            out.append({'time': float(t[k + 1]), 'segment': j, 'kind': 'burnout',
                        'area_lost_cm2': float(area[k] * 1e4),
                        'text': f"the {label} burns out (its web is used up), taking "
                                f"{area[k] * 1e4:.0f} cm^2 of burning surface with it"})
    return sorted(out, key=lambda e: e['time'])


def _segment_change(d: dict, j: int, a: float, b: float) -> dict:
    """How segment j's burning area changed between times a and b, split
    into its parts (cm^2). Core area is perimeter x burning length, so its
    change splits exactly into a perimeter part and a length part:
    P1 L1 - P0 L0 = mean(L) (P1 - P0) + mean(P) (L1 - L0). If the segment
    burns out inside the window, the parts run up to its last burning step
    and the area it had then is reported as lost at burnout."""
    t = d['time']
    lit = np.nonzero(d['seg_area'][:, j] > 0)[0]
    last = t[lit[-1]] if len(lit) else t[0]
    out_in_window = len(lit) and a < last < b and lit[-1] < len(t) - 2
    e = min(b, last) if len(lit) else a
    if e < a:
        e = a

    def v(key, x):
        return _at(t, d[key][:, j], x)
    p0, p1 = v('seg_core_perimeter', a), v('seg_core_perimeter', e)
    l0, l1 = v('seg_core_length', a), v('seg_core_length', e)
    return {'segment': j, 'label': d['labels'][j], 'type': d['stack']['segments'][j]['type'],
            'perimeter_cm2': (l0 + l1) / 2 * (p1 - p0) * 1e4,
            'perimeter_rel': (p1 - p0) / p0 if p0 > 0 else 0.0,
            'length_cm2': (p0 + p1) / 2 * (l1 - l0) * 1e4,
            'length_rel': (l1 - l0) / l0 if l0 > 0 else 0.0,
            'faces_cm2': (v('seg_face_area', e) - v('seg_face_area', a)) * 1e4,
            'burnout_cm2': -v('seg_area', e) * 1e4 if out_in_window else 0.0}


def anatomy(d: dict) -> dict:
    """Facts and sentences on why the design's curve has its shape."""
    t = d['time']
    ph = phases(t, d['thrust'])
    events = _events(d)
    total = d['seg_area'].sum(axis=1)
    facts = []
    for p in ph:
        a, b = p['t0'], p['t1']
        seg = [_segment_change(d, j, a, b) for j in range(len(d['labels']))]
        facts.append({
            **p,
            'thrust': [_at(t, d['thrust'], a), _at(t, d['thrust'], b)],
            'kn': [_at(t, d['kn'], a), _at(t, d['kn'], b)],
            'pressure_mpa': [_at(t, d['pressure'], a) / 1e6, _at(t, d['pressure'], b) / 1e6],
            'area_cm2': [_at(t, total, a) * 1e4, _at(t, total, b) * 1e4],
            'segments': seg,
            'events': [e for e in events if a <= e['time'] <= b],
            'all_events': events,
        })
    for f in facts:
        f['pressure_kn'] = _phase_exponent(f, d['propellant'])
    text = _anatomy_text(facts, d['propellant']['name'])
    for f in facts:
        del f['all_events']
    return {'phases': facts, 'events': events, 'propellant': d['propellant']['name'],
            'text': text}


def _phase_exponent(f: dict, prop: dict) -> dict:
    """How strongly pressure followed Kn in a phase: the measured ratio
    ln(P1/P0) / ln(Kn1/Kn0), and what the propellant's burn rate law says
    at the phase's mean pressure (steady state Pc ~ Kn^(1/(1-n)))."""
    k0, k1 = f['kn']
    p0, p1 = f['pressure_mpa']
    measured = (math.log(p1 / p0) / math.log(k1 / k0)
                if min(k0, k1, p0, p1) > 0 and abs(k1 / k0 - 1) > 0.03 else None)
    def band(pr):
        return next((t for t in prop['tabs'] if t['minPressure'] <= pr <= t['maxPressure']), None)
    tab = band(p0 * 1e6)
    if tab is None or band(p1 * 1e6) is not tab:
        tab = None  # the phase crosses burn rate bands: no single n applies
    return {'measured': measured, 'n': None if tab is None else tab['n'],
            'band_mpa': None if tab is None else [tab['minPressure'] / 1e6,
                                                   tab['maxPressure'] / 1e6],
            'law': None if tab is None else 1 / (1 - tab['n'])}


def _rel(v):
    return (v[1] - v[0]) / v[0] if abs(v[0]) > 1e-12 else float('nan')


def _perimeter_reason(s: dict, phase: dict) -> str:
    if s['perimeter_cm2'] > 0:
        return 'the port widens as it burns outward'
    fins = [e for e in phase.get('all_events', []) if e['kind'] == 'fins_gone'
            and e['segment'] == s['segment']]
    if s['type'] == 'Finocyl' and fins and fins[0]['time'] > phase['t0']:
        return 'its fins burn away'
    if s['type'] == 'Star':
        return 'the star points burn back and the front reaches the case wall'
    return 'the burning front reaches the case wall in places'


def _anatomy_text(facts, propellant) -> list:
    lines = [f"Thrust follows chamber pressure, and pressure follows Kn (burning area over "
             f"throat area); how strongly depends on the {propellant} burn rate exponent n at "
             f"that pressure (steady state: pressure ~ Kn^(1/(1-n))). Each phase below gives "
             f"the burning area, Kn and pressure the simulation logged."]
    for p in facts:
        head = (f"{p['t0']:.2f} to {p['t1']:.2f} s, thrust {p['trend']} "
                f"({p['thrust'][0]:.0f} to {p['thrust'][1]:.0f} N, {_pct(_rel(p['thrust']))}).")
        body = (f" Burning area {_pct(_rel(p['area_cm2']))} ({p['area_cm2'][0]:.0f} to "
                f"{p['area_cm2'][1]:.0f} cm^2), Kn {p['kn'][0]:.0f} to {p['kn'][1]:.0f}, "
                f"pressure {p['pressure_mpa'][0]:.2f} to {p['pressure_mpa'][1]:.2f} MPa.")
        moves = []
        for s in p['segments']:
            lab = s['label']
            if s['perimeter_cm2']:
                why = _perimeter_reason(s, p)
                moves.append((abs(s['perimeter_cm2']), f"{lab} core {s['perimeter_cm2']:+.0f} "
                              f"cm^2 from perimeter {_pct(s['perimeter_rel'])} ({why})"))
            if s['length_cm2']:
                moves.append((abs(s['length_cm2']), f"{lab} core {s['length_cm2']:+.0f} cm^2 "
                              f"from burning length {_pct(s['length_rel'])} (its uninhibited "
                              f"ends burn back)"))
            if s['faces_cm2']:
                moves.append((abs(s['faces_cm2']), f"{lab} end faces {s['faces_cm2']:+.0f} "
                              f"cm^2 ({'they shrink as the port widens' if s['faces_cm2'] < 0 else 'they grow'})"))
            if s['burnout_cm2']:
                moves.append((abs(s['burnout_cm2']), f"{lab} {s['burnout_cm2']:+.0f} cm^2 at "
                              f"burnout"))
        size = sum(m[0] for m in moves)
        named = [m for m in sorted(moves, key=lambda m: -m[0])
                 if size > 0 and m[0] / size >= CONTRIB_SHARE][:4]
        why = ''
        if named:
            why = ' Main changes: ' + '; '.join(m[1] for m in named) + '.'
            gain = sum(s[k] for s in p['segments'] for k in AREA_PARTS if s[k] > 0)
            loss = sum(s[k] for s in p['segments'] for k in AREA_PARTS if s[k] < 0)
            if gain > 0 and loss < 0:
                if p['trend'] == 'level':
                    why += (f" Gains ({gain:+.0f} cm^2) and losses ({loss:+.0f} cm^2) nearly "
                            f"cancel, which is what keeps the burning area and thrust level.")
                elif p['trend'] == 'rising':
                    why += f" Gains ({gain:+.0f} cm^2) outweigh losses ({loss:+.0f} cm^2)."
                else:
                    why += f" Losses ({loss:+.0f} cm^2) outweigh gains ({gain:+.0f} cm^2)."
        ev = ''.join(f" At {e['time']:.2f} s {e['text']}." for e in p['events'])
        pk, law = p['pressure_kn'], ''
        if pk['measured'] is not None and pk['n'] is None:
            law = (f" Pressure moved {pk['measured']:.2f} times as much as Kn (log terms); the "
                   f"pressure crosses {propellant} burn rate bands here, so no single n applies.")
        elif pk['measured'] is not None:
            law = (f" Pressure moved {pk['measured']:.2f} times as much as Kn (log terms); "
                   f"{propellant} has n = {pk['n']:.3f} between "
                   f"{pk['band_mpa'][0]:.2f} and {pk['band_mpa'][1]:.2f} MPa, which predicts "
                   f"{pk['law']:.2f}.")
        lines.append(head + body + why + ev + law)
    return lines


# --------------------------------------------------------------------------
# 2. Drivers: one-at-a-time sensitivity on the real simulator
# --------------------------------------------------------------------------

def _dims(stack: dict) -> list:
    """(path, label, is_integer) for every dimension of a stack design."""
    out = [(('diameter',), KEY_NAMES['diameter'], False),
           (('throat',), KEY_NAMES['throat'], False),
           (('exit',), KEY_NAMES['exit'], False)]
    labels = [s['type'] if len(stack['segments']) == 1 else f"{s['type']} seg {i + 1}"
              for i, s in enumerate(stack['segments'])]
    for i, s in enumerate(stack['segments']):
        for k in s:
            if k == 'type' or (s['type'] == 'EndBurner' and k == 'inhibitedEnds'):
                continue
            out.append((('segments', i, k), f"{labels[i]} {KEY_NAMES.get(k, k)}",
                        k in INTEGER_KEYS))
    return out


def _get(stack, path):
    v = stack
    for p in path:
        v = v[p]
    return v


def _set(stack, path, value):
    s = json.loads(json.dumps(stack))
    v = s
    for p in path[:-1]:
        v = v[p]
    v[path[-1]] = value
    return s


def _run(job):
    """(stack, target) -> outputs dict or None. Top level so it pickles."""
    stack, target = job
    try:
        sim = run_stack_sim(stack)
    except Exception:
        return None
    if not sim['time'] or len(sim['time']) < 3:
        return None
    out = summary_of(sim['time'], sim['thrust'], sim['pressure'])
    out['alerts'] = sim['alerts']
    if target is not None:
        out['match_error'] = thrust_match(sim['time'], sim['thrust'], *target)['match_error']
    return out


def drivers(params: dict, target=None, rel=REL_STEP, pool=None) -> dict:
    """Moves every dimension by +/-rel (integers by +/-1) and re-simulates.
    target = (time, thrust) or None. Returns {'base', 'rows', 'text'}; each
    row holds the dimension, its moves and, per output, the effect."""
    stack = as_stack(params)
    base = _run((stack, target))
    if base is None:
        raise RuntimeError('the design itself does not simulate')
    jobs, meta = [], []
    for path, label, is_int in _dims(stack):
        v = _get(stack, path)
        if is_int:
            lo, hi = INTEGER_KEYS[path[-1]]
            moves = [m for m in (v - 1, v + 1) if lo <= m <= hi]
        else:
            moves = [v * (1 - rel), v * (1 + rel)]
        for m in moves:
            jobs.append((_set(stack, path, m), target))
            meta.append((path, label, is_int, v, m))
    res = pool.map(_run, jobs) if pool else list(map(_run, jobs))
    rows = {}
    for (path, label, is_int, v, m), r in zip(meta, res):
        row = rows.setdefault(label, {'dim': label, 'path': list(path), 'integer': is_int,
                                      'value': v, 'moves': []})
        mv = {'to': m, 'ok': r is not None}
        if r is not None:
            for k in OUTPUTS:
                mv[k] = (r[k] - base[k]) / base[k] if base[k] else 0.0
            if target is not None:
                mv['match_error'] = r['match_error']
            mv['new_alerts'] = sorted(set(r['alerts']) - set(base['alerts']))
        row['moves'].append(mv)
    for row in rows.values():
        ok = [mv for mv in row['moves'] if mv['ok']]
        row['effect'] = {}
        for k in OUTPUTS:
            # size of the effect: elasticity for continuous dimensions
            # (% output per % input, central difference when both moves ran),
            # largest change for a one-step integer move
            vals = [mv[k] for mv in ok]
            if not vals:
                row['effect'][k] = None
            elif row['integer']:
                row['effect'][k] = max(vals, key=abs)
            elif len(ok) == 2:
                row['effect'][k] = (ok[1][k] - ok[0][k]) / (2 * rel)
            else:
                sign = 1 if ok[0]['to'] > row['value'] else -1
                row['effect'][k] = sign * ok[0][k] / rel
    out = {'base': {k: base[k] for k in base if k != 'alerts'}, 'base_alerts': base['alerts'],
           'rel_step': rel, 'rows': list(rows.values())}
    out['text'] = _drivers_text(out, target is not None)
    return out


def _fmt_move(row, mv):
    if row['integer']:
        return f"{row['dim']} {row['value']} to {mv['to']}"
    return f"{row['dim']} {'+' if mv['to'] > row['value'] else '-'}{REL_STEP:.0%}"


def _drivers_text(dr, with_target) -> list:
    lines = [f"Each dimension was moved by {dr['rel_step']:.0%} either way (whole numbers by "
             f"one step) and the motor re-simulated. Elasticity = % change of the output per "
             f"% change of the dimension."]
    cont = [r for r in dr['rows'] if not r['integer']]
    for k in ('total_impulse', 'peak_thrust', 'burn_time', 'peak_pressure'):
        ranked = sorted((r for r in cont if r['effect'][k] is not None),
                        key=lambda r: -abs(r['effect'][k]))[:3]
        if ranked:
            lines.append(f"{OUTPUT_NAMES[k].capitalize()} is most sensitive to " + ', '.join(
                f"{r['dim']} ({r['effect'][k]:+.2f})" for r in ranked) + '.')
    ints = [r for r in dr['rows'] if r['integer']]
    for r in ints:
        bits = [f"{r['value']} to {mv['to']}: impulse {_pct(mv['total_impulse'])}, peak thrust "
                f"{_pct(mv['peak_thrust'])}" for mv in r['moves'] if mv['ok']]
        if bits:
            lines.append(f"{r['dim'][0].upper()}{r['dim'][1:]} " + '; '.join(bits) + '.')
    if with_target:
        base = dr['base']['match_error']
        better = []
        for r in dr['rows']:
            for mv in r['moves']:
                if mv['ok'] and mv['match_error'] < base - 1e-4:
                    better.append((mv['match_error'], r, mv))
        better.sort(key=lambda x: x[0])
        if better:
            parts = []
            for err, r, mv in better[:4]:
                note = f"{err:.3f}"
                if mv['peak_pressure']:
                    note += f", peak pressure {_pct(mv['peak_pressure'])}"
                if mv['new_alerts']:
                    note += f", but triggers: {'; '.join(mv['new_alerts'])}"
                parts.append(f"{_fmt_move(r, mv)} ({note})")
            lines.append(f"Single moves that lower the match error from {base:.3f}: "
                         + '; '.join(parts) + '. A move that helps but trips an alert or the '
                         'pressure limit marks a limit that is holding the design back.')
        else:
            lines.append(f"No single {REL_STEP:.0%} move lowers the match error from "
                         f"{base:.3f}: the design sits at a local optimum of every dimension.")
    return lines


# --------------------------------------------------------------------------
# 3. Why this design and not the runner-up
# --------------------------------------------------------------------------

def windows_error(time, thrust, target_time, target_thrust, windows, dt=0.005) -> list:
    """Per time window: mean signed thrust difference as a fraction of the
    target's average thrust, and the window's share of the squared error
    over the whole burn (the nrmse term of the match score)."""
    grid = np.arange(0, max(time[-1], target_time[-1]) + dt, dt)
    c = resample_to_grid(np.asarray(time, float), np.asarray(thrust, float), grid)
    g = resample_to_grid(np.asarray(target_time, float), np.asarray(target_thrust, float), grid)
    c0, c1 = burn_window(grid, c)
    g0, g1 = burn_window(grid, g)
    in_burn = (grid >= min(c0, g0)) & (grid <= max(c1, g1))
    avg = np.trapezoid(g, grid) / (g1 - g0)
    sq_total = np.sum((c - g)[in_burn] ** 2)
    out = []
    for w in windows:
        m = in_burn & (grid >= w['t0']) & (grid <= w['t1'] + 1e-9)
        if not m.any():
            continue
        diff = c[m] - g[m]
        out.append({'t0': w['t0'], 't1': w['t1'], 'label': w.get('label', w.get('trend', '')),
                    'mean_diff': float(diff.mean() / avg),
                    'rms_diff': float(np.sqrt(np.mean(diff ** 2)) / avg),
                    'share': float(np.sum(diff ** 2) / sq_total) if sq_total else 0.0,
                    'sq': float(np.sum(diff ** 2))})
    return out


def target_windows(target_time, target_thrust) -> list:
    """The target's own phases, at a finer grain than the anatomy (so a
    short ignition spike gets its own window), plus a tail window after its
    burn ends (a design that burns on too long loses there)."""
    w = [{**p, 'label': f"target {p['trend']}"}
         for p in phases(target_time, target_thrust, min_frac=0.03)]
    if w:
        w.append({'t0': w[-1]['t1'], 't1': w[-1]['t1'] + 10.0, 'label': 'after target burnout'})
    return w


def best_per_grain(results: list) -> dict:
    """{grain: entry} from match_curve.py --save-json results: the best
    eligible (penalty 0) entry of each grain type or stack, taken from the
    buildable stage when the run snapped designs to buildable sizes (that
    is what match_curve picks from), otherwise from any stage."""
    entries = [r for r in results if 'match' in r and 'time' in r and r.get('penalty', 0) == 0]
    if any(r['stage'] == 'buildable' for r in entries):
        entries = [r for r in entries if r['stage'] == 'buildable']
    best = {}
    for r in entries:
        g = r['grain']
        if g not in best or r['match']['match_error'] < best[g]['match']['match_error']:
            best[g] = r
    return dict(sorted(best.items(), key=lambda kv: kv[1]['match']['match_error']))


def why_this(results: list, target_time, target_thrust, pick: str = None, n_others=3) -> dict:
    best = best_per_grain(results)
    if not best:
        return {'text': ['No eligible designs in the results file.'], 'ranking': []}
    pick = pick or next(iter(best))
    chosen = best[pick]
    windows = target_windows(target_time, target_thrust)
    tph = phases(target_time, target_thrust)

    def terms(m):
        return {'nrmse': m['nrmse'], 'impulse': 0.5 * abs(m['impulse_error']),
                'burn_time': 0.5 * abs(m['burn_time_error']), 'total': m['match_error']}
    ranking = []
    for g, e in best.items():
        ranking.append({'grain': g, 'terms': terms(e['match']),
                        'match': {k: e['match'][k] for k in ('impulse_error', 'burn_time_error',
                                                             'peak_thrust_error', 'nrmse')},
                        'phases': [p['trend'] for p in phases(e['time'], e['thrust'])],
                        'windows': windows_error(e['time'], e['thrust'], target_time,
                                                 target_thrust, windows)})
    lines = [f"The target's shape: " + ', then '.join(
        f"{p['trend']} {p['t0']:.2f} to {p['t1']:.2f} s" for p in tph) + '.']
    me = next(r for r in ranking if r['grain'] == pick)
    lines.append(
        f"{pick} has the lowest match error, {me['terms']['total']:.3f} = thrust RMS "
        f"{me['terms']['nrmse']:.3f} + impulse {me['terms']['impulse']:.3f} + burn time "
        f"{me['terms']['burn_time']:.3f}. Its curve is " + ', then '.join(me['phases']) + '.')
    for r in [r for r in ranking if r['grain'] != pick][:n_others]:
        worst = max(r['windows'], key=lambda w: w['sq'] - next(
            (x['sq'] for x in me['windows'] if x['t0'] == w['t0']), 0.0), default=None)
        gap = r['terms']['total'] - me['terms']['total']
        part = max(('nrmse', 'impulse', 'burn_time'),
                   key=lambda k: r['terms'][k] - me['terms'][k])
        text = (f"{r['grain']} scores {r['terms']['total']:.3f} ({gap:+.3f}); most of the gap is "
                f"in the {'thrust RMS' if part == 'nrmse' else part.replace('_', ' ')} term "
                f"({r['terms'][part]:.3f} vs {me['terms'][part]:.3f}). Its curve is "
                + ', then '.join(r['phases']) + '.')
        if worst is not None:
            mine = next((x for x in me['windows'] if x['t0'] == worst['t0']), None)
            text += (f" Its largest extra error is during {worst['label']} ({worst['t0']:.2f} to "
                     f"{min(worst['t1'], 99):.2f} s): RMS thrust difference "
                     f"{worst['rms_diff']:.0%} of the target's average thrust"
                     + (f" against {mine['rms_diff']:.0%} for {pick}" if mine else '')
                     + f", {'above' if worst['mean_diff'] > 0 else 'below'} the target on "
                       f"average.")
        lines.append(text)
    return {'pick': pick, 'ranking': ranking, 'text': lines}


# --------------------------------------------------------------------------
# 4. Why the match is not better
# --------------------------------------------------------------------------

def space_for(params: dict, diameter_window=None, envelope=None):
    """The search space match_curve.py would refine this design in."""
    from design_agent import match_curve as mc
    from design_agent import stacks
    from simulator_bridge.motor_class import DIAMETER_WINDOW
    kind = grain_kind(params)
    window = diameter_window or DIAMETER_WINDOW
    if kind == 'Stack':
        env = envelope or dataclasses.replace(stacks.DEFAULT_ENVELOPE, diameter=tuple(window))
        return stacks.StackSpace(tuple(s['type'] for s in params['segments']), env)
    return mc.GrainSpace(kind, window)


class Widened:
    """A search space with every continuous bound pushed out by `factor`
    of its span on each side (kept positive); integers and the diameter
    window are left alone."""

    def __init__(self, space, factor=0.5):
        self.space, self.factor = space, factor

    @property
    def bounds(self):
        out = []
        for i, (lo, hi) in enumerate(self.space.bounds):
            if i == 0 or i in self.space.integer_dims:
                out.append((lo, hi))
            else:
                span = hi - lo
                out.append((max(lo - self.factor * span, lo * 0.25), hi + self.factor * span))
        return out

    def __getattr__(self, a):
        if a in ('space', 'factor', '__setstate__', '__getstate__'):
            raise AttributeError(a)  # unpickling in a worker, before __init__ ran
        return getattr(self.space, a)


def _refine_job(job):
    """Nelder-Mead on the real simulator from params with some limits
    lifted. job = (space, params, target, evals, max_pressure, case_spec,
    use_alerts). Same objective as match_curve.refine()."""
    from design_agent import match_curve as mc
    import design_agent.search_multigrain as sm
    space, params, target, evals, max_pressure, case_spec, use_alerts = job
    x0 = np.array(space.encode(params), dtype=float)
    free = [i for i in range(len(x0)) if i not in space.integer_dims]
    lo, hi = np.array(space.bounds, dtype=float).T
    best = {'objective': math.inf}

    def objective(z):
        x = x0.copy()
        x[free] = np.clip(z, lo[free], hi[free])
        p = space.decode(x)
        try:
            sim = space.simulate(p)
            m = thrust_match(sim['time'], sim['thrust'], *target)
        except Exception:
            return mc.SIM_FAIL_PENALTY
        alerts = sim['alerts'] if use_alerts else []
        pen = mc.constraint_penalty(p, alerts, sim['peak_pressure'], max_pressure, case_spec)
        obj = m['match_error'] + pen
        if obj < best['objective']:
            best.update(objective=obj, params=p, match_error=m['match_error'], penalty=pen,
                        alerts=sim['alerts'], peak_pressure=sim['peak_pressure'],
                        flagged=sm.is_flagged(sim['alerts']),
                        time=list(sim['time']), thrust=list(sim['thrust']))
        return obj

    minimize(objective, x0[free], method='Nelder-Mead',
             options={'maxfev': evals, 'xatol': 1e-6, 'fatol': 1e-5})
    return best if 'params' in best else None


def _flagging(alerts) -> list:
    """The alerts that make match_curve.py reject a design."""
    import design_agent.search_multigrain as sm
    return [a for a in alerts if sm.is_flagged([a])]


def limit_margins(d: dict, max_pressure=None, case_spec=None) -> list:
    """How close the design is to each limit, from its own simulation."""
    from structural_tools.casing import check_structure
    cfg, out = d['config'], []
    peak_p = float(d['pressure'].max())
    if max_pressure:
        out.append({'limit': 'pressure cap', 'value': peak_p / 1e6, 'limit_value': max_pressure / 1e6,
                    'unit': 'MPa', 'margin': 1 - peak_p / max_pressure})
    if case_spec is not None:
        st = check_structure(d['params'], peak_p, case_spec)
        out.append({'limit': 'case strength (min margin of safety)', 'value': st['min_margin'],
                    'limit_value': 0.0, 'unit': '', 'margin': st['min_margin']})
    port0 = d['seg_port_area'][0, -1]
    if np.isfinite(port0):
        ratio = port0 / d['throat_area']
        out.append({'limit': 'port/throat ratio at ignition (nozzle-end port)', 'value': ratio,
                    'limit_value': cfg['minPortThroat'], 'unit': '',
                    'margin': ratio / cfg['minPortThroat'] - 1})
    flux = float(np.nanmax(d['seg_mass_flux'])) if d['seg_mass_flux'].size else 0.0
    out.append({'limit': 'peak mass flux', 'value': flux, 'limit_value': cfg['maxMassFlux'],
                'unit': 'kg/m^2/s', 'margin': 1 - flux / cfg['maxMassFlux']})
    return sorted(out, key=lambda m: m['margin'])


def why_not_better(params: dict, target_time, target_thrust, max_pressure=None,
                   case_spec=None, evals=40, pool=None, detail=None, space=None) -> dict:
    target = (np.asarray(target_time, float), np.asarray(target_thrust, float))
    d = detail or simulate_detailed(params)
    m = thrust_match(d['time'], d['thrust'], *target)
    win = windows_error(d['time'], d['thrust'], *target, target_windows(*target))
    margins = limit_margins(d, max_pressure, case_spec)
    space = space or space_for(params)
    p0 = d['params']
    runs = {'control (all limits kept)': (space, max_pressure, case_spec, True)}
    if max_pressure or case_spec is not None:
        runs['pressure cap and case strength lifted'] = (space, None, None, True)
    runs['port/throat and mass flux alerts lifted'] = (space, max_pressure, case_spec, False)
    runs['search envelope widened 50% each way'] = (Widened(space), max_pressure, case_spec, True)
    jobs = [(sp, p0, target, evals, mp, cs, al) for sp, mp, cs, al in runs.values()]
    res = pool.map(_refine_job, jobs, chunksize=1) if pool else list(map(_refine_job, jobs))
    cf = []
    for name, r in zip(runs, res):
        cf.append({'run': name, 'ok': r is not None,
                   'match_error': None if r is None else r['match_error'],
                   'peak_pressure_mpa': None if r is None else r['peak_pressure'] / 1e6,
                   'alerts': [] if r is None else r['alerts'],
                   'flagged_alerts': [] if r is None else _flagging(r['alerts']),
                   'params': None if r is None else r['params'],
                   'time': None if r is None else r['time'],
                   'thrust': None if r is None else r['thrust']})
    control = cf[0]['match_error'] if cf[0]['ok'] else m['match_error']
    for c in cf[1:]:
        c['gain_vs_control'] = None if not c['ok'] else control - c['match_error']
        c['binding'] = bool(c['ok'] and c['gain_vs_control'] > max(BINDING_GAIN, 0.1 * control))
    ti, tf = target
    k = int(np.argmax(tf))
    peak = {'target_time': float(ti[k]), 'target_thrust': float(tf[k]),
            'design_thrust_then': _at(d['time'], d['thrust'], float(ti[k])),
            'design_peak': float(d['thrust'].max()),
            'design_peak_time': float(d['time'][int(np.argmax(d['thrust']))])}
    out = {'peak': peak,
           'match': {k: m[k] for k in ('match_error', 'nrmse', 'impulse_error',
                                       'burn_time_error', 'peak_thrust_error')},
           'windows': win, 'margins': margins, 'counterfactuals': cf, 'evals': evals}
    out['text'] = _why_not_text(out)
    return out


def _why_not_text(w) -> list:
    m = w['match']
    lines = [f"Match error {m['match_error']:.3f}: thrust RMS {m['nrmse']:.3f}, impulse "
             f"{_pct(m['impulse_error'])}, burn time {_pct(m['burn_time_error'])}, peak thrust "
             f"{_pct(m['peak_thrust_error'])}."]
    top = sorted(w['windows'], key=lambda x: -x['share'])[:2]
    if top:
        lines.append('Where the remaining thrust error sits: ' + '; '.join(
            f"{x['share']:.0%} during {x['label']} ({x['t0']:.2f} to {min(x['t1'], 99):.2f} s), "
            f"where the design is {'above' if x['mean_diff'] > 0 else 'below'} the target by "
            f"{abs(x['mean_diff']):.0%} of its average thrust" for x in top) + '.')
    pk = w['peak']
    if abs(m['peak_thrust_error']) > 0.15:
        lines.append(f"Peak: the target peaks at {pk['target_thrust']:.0f} N at "
                     f"{pk['target_time']:.2f} s, where the design gives "
                     f"{pk['design_thrust_then']:.0f} N; the design's own peak is "
                     f"{pk['design_peak']:.0f} N at {pk['design_peak_time']:.2f} s. A short "
                     f"peak weighs little in the score, which integrates over the burn.")
    near = [x for x in w['margins'] if x['margin'] < 0.15]
    if near:
        lines.append('Limits the design is at or near: ' + '; '.join(
            f"{x['limit']} {x['value']:.2f}{(' ' + x['unit']) if x['unit'] else ''} "
            f"(limit {x['limit_value']:.2f}, margin {x['margin']:+.0%})" for x in near) + '.')
    else:
        lines.append('The design is at least 15% inside every limit checked ('
                     + ', '.join(x['limit'] for x in w['margins']) + ').')
    cf = w['counterfactuals']
    ctrl = cf[0]
    if ctrl['ok'] and m['match_error'] - ctrl['match_error'] > BINDING_GAIN:
        lines.append(f"A plain re-search from this design with every limit kept already reaches "
                     f"{ctrl['match_error']:.3f}, so {m['match_error'] - ctrl['match_error']:.3f} "
                     f"of the error is search budget or rounding to buildable sizes, not a limit.")
    if ctrl['ok']:
        lines.append(f"Counterfactual searches ({w['evals']} simulations each, Nelder-Mead from "
                     f"this design). Control with every limit kept: {ctrl['match_error']:.3f}.")
    binding = []
    for c in cf[1:]:
        if not c['ok']:
            lines.append(f"{c['run'].capitalize()}: every simulation failed.")
            continue
        verdict = 'binding' if c['binding'] else 'not binding'
        lines.append(f"{c['run'].capitalize()}: {c['match_error']:.3f} "
                     f"({c['gain_vs_control']:+.3f} vs control), {verdict}"
                     + (f"; its best design runs at {c['peak_pressure_mpa']:.2f} MPa peak"
                        if 'pressure' in c['run'] else '')
                     + (f"; its design triggers: {'; '.join(c['flagged_alerts'])}"
                        if 'alerts' in c['run'] and c['flagged_alerts'] else '') + '.')
        if c['binding']:
            binding.append(c['run'])
    if binding:
        lines.append('So the match is held back by: ' + '; '.join(binding) + '.')
    elif ctrl['ok']:
        lines.append(
            "No lifted limit beats the control search, so the remaining error is not caused by "
            "the pressure or case limits, the alerts or the envelope. It comes from what this "
            "grain layout can do with this propellant in this simulator (openMotor is 0-D and "
            "erosive burning is off by default), which a different layout or physics would "
            "have to change. This is a statement about the model, tested only for the limits "
            "listed above.")
    return lines


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def describe_design(params: dict) -> str:
    stack = as_stack(params)
    segs = []
    for s in stack['segments']:
        bits = [f"{KEY_NAMES.get(k, k)} {v * 1000:.1f} mm" if isinstance(v, float)
                else f"{KEY_NAMES.get(k, k)} {v}" for k, v in s.items() if k != 'type']
        segs.append(f"{s['type']} ({', '.join(bits)})")
    return (f"grain diameter {stack['diameter'] * 1000:.1f} mm, throat {stack['throat'] * 1000:.2f}"
            f" mm, exit {stack['exit'] * 1000:.2f} mm; head end first: " + ' + '.join(segs))


def explain_design(params: dict, target=None, results=None, pick=None, max_pressure=None,
                   case_spec=None, evals=40, workers=1, out_dir=None, name=None,
                   space=None, pool=None) -> dict:
    """Runs every part that applies and writes report.md, facts.json and
    explain.png to out_dir (if given). target = (time, thrust) or None.
    Uses `pool` if given, else its own pool of `workers` processes."""
    own = pool is None and workers > 1
    if own:
        pool = multiprocessing.Pool(workers)
    try:
        d = simulate_detailed(params)
        facts = {'design': params, 'name': name or d['kind'], 'kind': d['kind'],
                 'summary': summary_of(d['time'], d['thrust'], d['pressure']),
                 'alerts': d['alerts']}
        facts['anatomy'] = anatomy(d)
        facts['drivers'] = drivers(params, target, pool=pool)
        if target is not None:
            if results:
                facts['why_this'] = why_this(results, *target, pick=pick)
            facts['why_not_better'] = why_not_better(params, *target, max_pressure, case_spec,
                                                     evals, pool, detail=d, space=space)
    finally:
        if own:
            pool.close()
            pool.join()
    facts['report'] = report_md(facts)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, 'report.md'), 'w') as f:
            f.write(facts['report'])
        with open(os.path.join(out_dir, 'facts.json'), 'w') as f:
            json.dump(_jsonable(facts), f, indent=1)
        plot(d, facts, target, os.path.join(out_dir, 'explain.png'))
        save_curves(d, params, target, out_dir)
    return facts


def save_curves(d: dict, params: dict, target, out_dir: str, max_points: int = 600):
    """curves.json (the design's thrust, pressure, Kn and burning area per
    segment over time) and target.csv beside the report, for the interface."""
    t = np.asarray(d['time'], float)
    idx = np.unique(np.linspace(0, len(t) - 1, min(len(t), max_points)).astype(int))
    area = np.asarray(d['seg_area'], float)
    out = {'time': t[idx].tolist(),
           'thrust': np.asarray(d['thrust'], float)[idx].tolist(),
           'pressure': np.asarray(d['pressure'], float)[idx].tolist(),
           'kn': np.asarray(d['kn'], float)[idx].tolist(),
           'segments': segment_labels(as_stack(params)),
           'seg_area_cm2': (area[idx] * 1e4).T.tolist()}
    with open(os.path.join(out_dir, 'curves.json'), 'w') as f:
        json.dump(out, f)
    if target is not None:
        with open(os.path.join(out_dir, 'target.csv'), 'w') as f:
            f.write('time,thrust\n')
            for a, b in zip(*target):
                f.write(f'{float(a):.5f},{float(b):.4f}\n')


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if k not in ('time', 'thrust')
                or not isinstance(v, (list, np.ndarray)) or len(v) < 5}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def report_md(f: dict) -> str:
    s = f['summary']
    out = [f"# Why this design: {f['name']}", '',
           'Every statement below comes from openMotor simulations of this design or of a '
           'named change to it (numbers in facts.json). No surrogate or language model is '
           'involved.', '',
           f"**Design.** {describe_design(f['design'])}.", '',
           f"**Performance.** impulse {s['total_impulse']:.0f} Ns, peak thrust "
           f"{s['peak_thrust']:.0f} N, average {s['avg_thrust']:.0f} N, burn time "
           f"{s['burn_time']:.2f} s, peak pressure {s['peak_pressure'] / 1e6:.2f} MPa. Alerts: "
           f"{'; '.join(f['alerts']) or 'none'}.", '',
           '## Why the curve has this shape', '']
    out += [f"- {l}" for l in f['anatomy']['text']]
    out += ['', '## What drives it', '']
    out += [f"- {l}" for l in f['drivers']['text']]
    if 'why_this' in f:
        out += ['', '## Why this design and not the others', '']
        out += [f"- {l}" for l in f['why_this']['text']]
    if 'why_not_better' in f:
        out += ['', '## Why the match is not closer', '']
        out += [f"- {l}" for l in f['why_not_better']['text']]
    return '\n'.join(out) + '\n'


def plot(d, facts, target, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    colors = {'rising': '#d9ead3', 'level': '#eeeeee', 'falling': '#f4cccc'}
    for p in facts['anatomy']['phases']:
        ax.axvspan(p['t0'], p['t1'], color=colors[p['trend']], lw=0)
    ax.plot(d['time'], d['thrust'], color='#1b1f24', lw=2, label='design')
    if target is not None:
        ax.plot(target[0], target[1], '--', color='#c2410c', lw=1.5, label='target')
    for e in facts['anatomy']['events']:
        ax.axvline(e['time'], color='#2e4756', lw=0.8, ls=':')
    ax.set_xlabel('time (s)')
    ax.set_ylabel('thrust (N)')
    ax.set_title('Thrust, phases shaded (green rising, red falling)', fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.stackplot(d['time'], (d['seg_area'] * 1e4).T, labels=d['labels'], alpha=0.8)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('burning area (cm^2)')
    ax.set_title('Burning area by segment (motorlib)', fontsize=10)
    ax.legend(fontsize=7, loc='lower left')
    ax = axes[2]
    key = 'match_error' if target is not None else 'total_impulse'
    base = facts['drivers']['base'].get('match_error')

    def change(row, mv):
        return mv['match_error'] - base if key == 'match_error' else mv[key]
    rows = [r for r in facts['drivers']['rows'] if any(mv['ok'] for mv in r['moves'])]
    rows = sorted(rows, key=lambda r: max(abs(change(r, mv)) for mv in r['moves'] if mv['ok']))
    rows = rows[-10:]
    y = np.arange(len(rows))
    for side, off, color, lab in ((0, -0.2, '#2e4756', 'decrease (-5% or -1)'),
                                  (1, 0.2, '#c2410c', 'increase (+5% or +1)')):
        vals = []
        for r in rows:
            mvs = [mv for mv in r['moves'] if mv['ok'] and ((mv['to'] > r['value']) == bool(side))]
            vals.append(change(r, mvs[0]) if mvs else 0.0)
        ax.barh(y + off, vals, height=0.4, color=color, label=lab)
    ax.set_yticks(y, [r['dim'] for r in rows], fontsize=7)
    ax.axvline(0, color='k', lw=0.6)
    ax.set_xlabel('change in match error (negative = closer to target)' if key == 'match_error'
                  else 'relative change in impulse', fontsize=8)
    ax.legend(fontsize=7)
    ax.set_title('Drivers: one dimension moved, motor re-simulated', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    from design_agent.match_curve import read_target
    from simulator_bridge import physics
    from simulator_bridge.motor_class import add_class_args, diameter_window_from_args
    from simulator_bridge.propellants import add_propellant_arg, apply_propellant_arg
    from structural_tools.casing import add_structural_args, case_spec_from_args
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--results-json', help="match_curve.py --save-json output; explains its "
                                            "best design (or --pick) and compares the rest")
    src.add_argument('--params-json', help='a design as JSON text or a path to a JSON file')
    ap.add_argument('--pick', help='grain type or stack name to explain from --results-json')
    ap.add_argument('--target-csv', help='target thrust curve (time,thrust)')
    ap.add_argument('--max-pressure', type=float, default=None, help='Pa, as in match_curve.py')
    ap.add_argument('--evals', type=int, default=40,
                    help='simulations per counterfactual search')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--out-dir', default='outputs/explain')
    add_propellant_arg(ap)
    add_class_args(ap)
    add_structural_args(ap)
    physics.add_physics_args(ap)
    args = ap.parse_args()
    apply_propellant_arg(args)
    physics.apply_physics_args(args)
    case_spec = case_spec_from_args(args)
    target = read_target(args.target_csv) if args.target_csv else None
    results, name = None, None
    if args.results_json:
        with open(args.results_json) as f:
            results = json.load(f)
        best = best_per_grain(results)
        if not best:
            sys.exit('no eligible design in ' + args.results_json)
        name = args.pick or next(iter(best))
        if name not in best:
            sys.exit(f"--pick {name!r} not in results; have {', '.join(best)}")
        params = best[name]['params']
    else:
        text = args.params_json
        params = json.load(open(text)) if os.path.exists(text) else json.loads(text)
    space = space_for(params, diameter_window_from_args(args))
    facts = explain_design(params, target, results, name, args.max_pressure, case_spec,
                           args.evals, args.workers, args.out_dir, name, space)
    print(facts['report'])
    print(f"Wrote {args.out_dir}/report.md, facts.json, explain.png")


if __name__ == '__main__':
    main()
