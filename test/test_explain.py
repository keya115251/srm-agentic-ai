"""
Checks of the explanation layer (design_agent/explain.py,
simulator_bridge/detailed.py, surrogate/shap_explain.py): the detailed
simulation is the same motor as the wrappers, its per-segment burning areas
add up to motorlib's Kn, the core-area split is exact, phases are found on
simple curves, and the drivers and counterfactual parts give physically
sensible answers. Needs motorlib on PYTHONPATH (skipped otherwise).
"""
import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip('motorlib')

import design_agent.explain as ex
import design_agent.search_multigrain as sm
from simulator_bridge.detailed import as_stack, simulate_detailed

D, THROAT, EXIT = 0.083058, 0.01428, 0.045
DESIGNS = {
    'BATES': {'diameter': D, 'length': 0.1397, 'coreDiameter': 0.05, 'throat': THROAT,
              'exit': EXIT, 'inhibitedEnds': 0},
    'Finocyl': {'diameter': D, 'length': 0.14, 'coreDiameter': 0.03, 'numFins': 6,
                'finWidth': 0.006, 'finLength': 0.012, 'throat': 0.017, 'exit': EXIT,
                'inhibitedEnds': 1},
    'Star': {'diameter': D, 'length': 0.14, 'numPoints': 5, 'pointLength': 0.02,
             'pointWidth': 0.012, 'throat': 0.015, 'exit': EXIT, 'inhibitedEnds': 0},
    'Hybrid': {'diameter': D, 'finocylLength': 0.07, 'finocylCoreDiameter': 0.03, 'numFins': 6,
               'finWidth': 0.006, 'finLength': 0.012, 'batesLength': 0.0697,
               'batesCoreDiameter': 0.05, 'throat': 0.017, 'exit': EXIT},
}
STACK = {'diameter': D, 'throat': 0.017, 'exit': EXIT, 'segments': [
    {'type': 'Finocyl', 'length': 0.07, 'coreDiameter': 0.03, 'numFins': 6,
     'finWidth': 0.006, 'finLength': 0.012, 'inhibitedEnds': 0},
    {'type': 'BATES', 'length': 0.09, 'coreDiameter': 0.045, 'inhibitedEnds': 0}]}


@pytest.mark.parametrize('kind', list(DESIGNS))
def test_detailed_sim_is_the_wrappers_motor(kind):
    p = DESIGNS[kind]
    d = simulate_detailed(p)
    ref = sm.GRAINS[kind].simulate(p)
    assert d['kind'] == kind
    assert d['thrust'] == pytest.approx(ref['thrust'])
    assert d['alerts'] == ref['alerts']


@pytest.mark.parametrize('params', [DESIGNS['Finocyl'], DESIGNS['Star'], STACK])
def test_segment_areas_add_up_to_motorlib_kn(params):
    d = simulate_detailed(params)
    kn = d['seg_area'].sum(axis=1) / d['throat_area']
    # first and last logged steps are ignition and burnout bookkeeping
    assert kn[1:-1] == pytest.approx(d['kn'][1:-1], rel=1e-6)


def test_core_area_split_is_exact():
    d = simulate_detailed(STACK)
    t = d['time']
    a, b = t[2], t[len(t) // 3]
    for j in range(2):
        s = ex._segment_change(d, j, a, b)
        core = (ex._at(t, d['seg_core_area'][:, j], b) - ex._at(t, d['seg_core_area'][:, j], a))
        # the perimeter x length identity is exact at logged steps
        assert s['perimeter_cm2'] + s['length_cm2'] == pytest.approx(core * 1e4, rel=1e-6)


def test_phases_on_simple_curves():
    t = np.linspace(0, 2, 401)
    assert [p['trend'] for p in ex.phases(t, 100 + 100 * t)] == ['rising']
    assert [p['trend'] for p in ex.phases(t, np.full_like(t, 100.0))] == ['level']
    tri = np.where(t < 1, 50 + 100 * t, 150 - 100 * (t - 1))
    ph = ex.phases(t, tri)
    assert [p['trend'] for p in ph] == ['rising', 'falling']
    assert ph[0]['t1'] == pytest.approx(1.0, abs=0.1)


def test_anatomy_finds_fin_burnthrough_and_bates_regression():
    d = simulate_detailed(STACK)
    a = ex.anatomy(d)
    fins = [e for e in a['events'] if e['kind'] == 'fins_gone']
    assert fins and fins[0]['segment'] == 0
    # fins burn through when the regression reaches half the fin width
    k = np.searchsorted(d['time'], fins[0]['time'])
    assert d['regression'][k, 0] >= 0.003 > d['regression'][k - 1, 0]
    assert all(isinstance(line, str) and line for line in a['text'])


def test_drivers_signs_follow_the_physics():
    dr = ex.drivers(DESIGNS['BATES'])
    rows = {r['dim']: r for r in dr['rows']}
    # a bigger throat lowers Kn and so the pressure
    assert rows['throat diameter']['effect']['peak_pressure'] < 0
    # a longer grain carries more propellant: more impulse
    assert rows['BATES length']['effect']['total_impulse'] > 0
    inh = rows['BATES inhibited ends']
    assert [mv['to'] for mv in inh['moves']] == [1]  # 0 - 1 is out of range


def test_why_this_ranks_and_compares():
    t = np.linspace(0, 2, 201)
    target = (t, np.where(t < 1.8, 100.0, 0.0))

    def entry(grain, scale):
        f = np.where(t < 1.8, 100.0 * scale, 0.0)
        from design_agent.curve_matching import thrust_match
        return {'grain': grain, 'stage': 'refined', 'penalty': 0, 'params': {},
                'time': t.tolist(), 'thrust': f.tolist(),
                'match': thrust_match(t, f, *target)}
    res = [entry('A', 1.02), entry('B', 0.8), entry('C', 1.3),
           {**entry('D', 1.0), 'penalty': 1.0}]  # penalized: never picked
    w = ex.why_this(res, *target)
    assert w['pick'] == 'A'
    assert [r['grain'] for r in w['ranking']] == ['A', 'B', 'C']
    assert 'B scores' in ' '.join(w['text'])


def test_widened_space_pickles_and_widens():
    space = ex.space_for(as_stack(STACK))
    w = pickle.loads(pickle.dumps(ex.Widened(space)))
    for i, ((lo, hi), (wlo, whi)) in enumerate(zip(space.bounds, w.bounds)):
        if i == 0 or i in space.integer_dims:
            assert (lo, hi) == (wlo, whi)
        else:
            assert wlo <= lo and whi > hi and wlo > 0


def test_why_not_better_runs_counterfactuals():
    p = DESIGNS['BATES']
    sim = sm.GRAINS['BATES'].simulate(p)
    # target: the design itself, 10% stronger; a 4-eval search per run
    target = (np.array(sim['time']), np.array(sim['thrust']) * 1.1)
    w = ex.why_not_better(p, *target, max_pressure=None, case_spec=None, evals=4)
    names = [c['run'] for c in w['counterfactuals']]
    assert names[0].startswith('control') and len(names) == 3  # no pressure run without limits
    assert all('gain_vs_control' in c for c in w['counterfactuals'][1:])
    assert w['margins'] and w['text']


def test_shap_shares_sum_to_one():
    pytest.importorskip('shap')
    from surrogate import shap_explain as se
    X = se.sample_designs('BATES', 30, seed=0)
    raw = se.shap_raw('BATES', X[20:], X[:20])
    for shares in raw.values():
        assert sum(shares.values()) == pytest.approx(1.0)
