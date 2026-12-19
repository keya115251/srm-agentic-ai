"""The design tool's back end (ui/tool_api.py) turns matcher results into
the page's design objects."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ui'))

import tool_api as api  # noqa: E402

BATES = {'diameter': 0.1305, 'length': 0.184, 'coreDiameter': 0.065, 'throat': 0.0175,
         'exit': 0.0555, 'inhibitedEnds': 0}


def _result(grain, params, stage, err):
    return {'grain': grain, 'stage': stage, 'source': 'curve-model#0', 'params': params,
            'propellant': 'KNSB', 'peak_pressure': 3e6, 'alerts': [], 'penalty': 0.0,
            'time': [0, 1, 2], 'thrust': [0, 100, 0],
            'match': {'match_error': err, 'nrmse': err, 'impulse_error': 0.0,
                      'burn_time_error': 0.0, 'peak_thrust_error': 0.0, 'impulse': 100.0,
                      'burn_time': 2.0}}


def test_display_names():
    assert api.display_name('Stack Finocyl-BATES') == 'Finocyl–BATES'
    assert api.display_name('Stack EndBurner-Finocyl') == 'End-burner–Finocyl'
    assert api.display_name('BATES') == 'BATES'


def test_designs_from_prefers_buildable_and_keeps_ideal():
    built = dict(BATES, diameter=0.130)
    band = {'grain': 'BATES', 'stage': 'error_bands', 'n': 5, 'time': [0, 1], 'thrust_p5': [0, 1],
            'thrust_p50': [0, 1], 'thrust_p95': [0, 2], 'bad_fraction': 0.0,
            **{k: {'p5': 1.0, 'p50': 2.0, 'p95': 3.0} for k in
               ('impulse', 'burn_time', 'peak_thrust', 'peak_pressure', 'match_error')}}
    res = [_result('BATES', BATES, 'refined', 0.10), _result('BATES', built, 'buildable', 0.11), band]
    out = api.designs_from(res)
    ideal, b = out['ideal'][0], out['built'][0]
    assert not ideal['built'] and b['built']
    assert abs(b['D'] - 130.0) < 1e-9 and abs(b['idealD'] - 130.5) < 1e-9
    assert b['bands']['st']['P'] == [2e-6, 1e-6, 3e-6] and 'bands' not in ideal
    assert b['segs'] == [{'type': 'BATES', 'inh': 0}]
    # segment length back from the page's units: L = lens * 0.55 * D
    assert abs(b['lens'][0] * 0.55 * b['D'] - 184.0) < 1e-6
    assert len(b['curve']['t']) == len(b['pressure']) == len(b['kn']) > 10
