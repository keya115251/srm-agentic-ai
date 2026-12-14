"""
Checks of mixed grain stacks: the stack wrapper reproduces the single-grain
and hybrid wrappers when given the same grains, and the stack search space's
encode/decode are inverses. Needs openMotor's motorlib on PYTHONPATH (skipped
otherwise). Run with: python -m pytest test/
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip('motorlib')

from design_agent.stacks import StackEnvelope, StackSpace, default_layouts, parse_layout
from simulator_bridge.bates_motor import run_bates_sim
from simulator_bridge.common import DEFAULT_PROPELLANT
from simulator_bridge.hybrid_motor import run_hybrid_sim
from simulator_bridge.stack_motor import run_stack_sim

D, THROAT, EXIT = 0.083058, 0.01428, 0.045


def same_curve(a, b):
    assert a['time'] == pytest.approx(b['time'])
    assert a['thrust'] == pytest.approx(b['thrust'])
    assert a['alerts'] == b['alerts']


def test_one_bates_segment_matches_bates_wrapper():
    bates = {'diameter': D, 'length': 0.1397, 'coreDiameter': 0.05, 'throat': THROAT, 'exit': EXIT}
    stack = {'diameter': D, 'throat': THROAT, 'exit': EXIT,
             'segments': [{'type': 'BATES', 'length': 0.1397, 'coreDiameter': 0.05}]}
    same_curve(run_stack_sim(stack), run_bates_sim(bates))


def test_finocyl_bates_stack_matches_hybrid_wrapper():
    hybrid = {'diameter': D, 'finocylLength': 0.07, 'finocylCoreDiameter': 0.03, 'numFins': 6,
              'finWidth': 0.006, 'finLength': 0.012, 'batesLength': 0.0697,
              'batesCoreDiameter': 0.05, 'throat': 0.017, 'exit': 0.03}
    stack = {'diameter': D, 'throat': 0.017, 'exit': 0.03, 'segments': [
        {'type': 'Finocyl', 'length': 0.07, 'coreDiameter': 0.03, 'numFins': 6,
         'finWidth': 0.006, 'finLength': 0.012},
        {'type': 'BATES', 'length': 0.0697, 'coreDiameter': 0.05}]}
    same_curve(run_stack_sim(stack), run_hybrid_sim(hybrid))


def test_default_propellant_is_knsb_without_tail_off_alert():
    assert DEFAULT_PROPELLANT['name'] == 'KNSB'
    stack = {'diameter': D, 'throat': 0.017, 'exit': 0.03, 'segments': [
        {'type': 'Star', 'length': 0.07, 'numPoints': 5, 'pointLength': 0.03, 'pointWidth': 0.02},
        {'type': 'BATES', 'length': 0.09, 'coreDiameter': 0.045}]}
    s = run_stack_sim(stack)
    assert not any('propellant' in a for a in s['alerts'])


def test_layouts_and_round_trip():
    assert parse_layout('star-BATES,finocyl') == ('Star', 'BATES', 'Finocyl')
    with pytest.raises(ValueError):
        parse_layout('bates-moonburner')
    assert len(default_layouts(2)) == 12 and len(default_layouts((2, 3))) == 48
    layouts = default_layouts(2, mixed_only=True)
    assert len(layouts) == 9 and all(len(set(l)) == 2 for l in layouts)
    env = StackEnvelope(diameter=(0.03, 0.038), max_total_l_d=4.0)
    for layout in layouts + [('Finocyl', 'Star', 'BATES')]:
        space = StackSpace(layout, env)
        lo, hi = np.array(space.bounds).T
        p = space.decode(lo + 0.63 * (hi - lo))
        assert sum(s["length"] for s in p["segments"]) <= env.max_total_l_d * p["diameter"] + 1e-12
        assert 0.03 <= p['diameter'] <= 0.038
        p2 = space.decode(space.encode(p))
        for s1, s2 in zip(p['segments'], p2['segments']):
            assert s1['type'] == s2['type']
            assert all(s1[k] == pytest.approx(s2[k]) for k in s1 if k != 'type')


def test_inhibited_ends_round_trip_and_change_the_burn():
    space = StackSpace(('Finocyl', 'BATES', 'BATES'))
    for p in space.sample(6, seed=3):
        p2 = space.decode(space.encode(p))
        assert [s['inhibitedEnds'] for s in p['segments']] == \
               [s['inhibitedEnds'] for s in p2['segments']]
    base = {'diameter': 0.08, 'length': 0.24, 'coreDiameter': 0.03, 'throat': 0.02,
            'exit': 0.04}
    from simulator_bridge.bates_motor import run_bates_sim
    t0 = run_bates_sim(base)['burn_time']
    t2 = run_bates_sim({**base, 'inhibitedEnds': 2})['burn_time']
    assert t2 != pytest.approx(t0, rel=1e-3)


def test_end_burner_layouts():
    layouts = default_layouts()
    assert ('EndBurner',) in layouts and len(layouts) == 49
    assert all('EndBurner' not in l[1:] for l in layouts)
    with pytest.raises(ValueError):
        parse_layout('BATES-EndBurner')
    space = StackSpace(('EndBurner', 'BATES'))
    assert space.name == 'Stack EndBurner-BATES' and StackSpace(('EndBurner',)).name == 'EndBurner'
    p = space.sample(1, seed=2)[0]
    p2 = space.decode(space.encode(p))
    assert p2['segments'][0]['length'] == pytest.approx(p['segments'][0]['length'])


def test_end_burner_burns_neutrally():
    from simulator_bridge.stack_motor import run_stack_sim
    s = run_stack_sim({'diameter': 0.08, 'throat': 0.004, 'exit': 0.008,
                       'segments': [{'type': 'EndBurner', 'length': 0.16}]})
    t, f = np.array(s['time']), np.array(s['thrust'])
    mid = f[(t > 0.2 * t[-1]) & (t < 0.8 * t[-1])]
    assert s['burn_time'] > 10 and mid.std() / mid.mean() < 0.05


def test_propellant_choice(monkeypatch):
    from simulator_bridge import propellants as pr
    from simulator_bridge.bates_motor import run_bates_sim
    names = pr.propellants()
    assert {'KNSB', 'KNSU', 'KNDX', 'RCS-Blue-Thunder'} <= set(names)
    assert pr.resolve('blue thunder') == 'RCS-Blue-Thunder'
    assert all(p['tabs'][0]['minPressure'] == 0 for p in names.values())
    base = {'diameter': 0.05, 'length': 0.1, 'coreDiameter': 0.02, 'throat': 0.012,
            'exit': 0.025}
    knsb = run_bates_sim(base)['total_impulse']
    monkeypatch.setenv(pr.ENV, 'RCS-Blue-Thunder')
    assert pr.library_dir().endswith('RCS-Blue-Thunder')
    apcp = run_bates_sim(base)['total_impulse']
    assert apcp > 1.3 * knsb  # APCP's higher specific impulse


def test_several_propellants_parse(monkeypatch):
    import argparse
    from simulator_bridge import propellants as pr
    monkeypatch.delenv(pr.ENV, raising=False)
    p = argparse.ArgumentParser()
    pr.add_propellant_arg(p, multiple=True)
    args = p.parse_args(['--propellant', 'kndx', 'white lightning'])
    assert args.propellant == ['kndx', 'white lightning']
    assert pr.apply_propellant_arg(args) == 'KNDX'
    assert [pr.resolve(n) for n in args.propellant] == ['KNDX', 'RCS-White-Lightning']
