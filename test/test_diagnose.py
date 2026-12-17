"""
Checks of the Diagnostic Agent groundwork (diagnostic_agent/faults.py,
diagnose.py): faults change the simulation the way the physics says, the
misfit is zero for a curve against itself whatever its sampling and start
time, and a clean injected fault is found. Needs motorlib (skipped otherwise).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip('motorlib')

from diagnostic_agent.diagnose import diagnose, ignition_time, misfit
from diagnostic_agent.faults import faulted_stack, inhibited_segments, simulate_faulted
from simulator_bridge.stack_motor import run_stack_sim

D = 0.083058
BATES = {'diameter': D, 'length': 0.1397, 'coreDiameter': 0.05, 'throat': 0.01428,
         'exit': 0.045, 'inhibitedEnds': 1}


def _peak(sim, key):
    return float(np.max(sim[key]))


def test_no_fault_is_the_design():
    a = simulate_faulted(BATES, {})
    b = run_stack_sim(faulted_stack(BATES, {}))
    assert a['thrust'] == pytest.approx(b['thrust'])


def test_faults_move_the_curve_the_right_way():
    base = simulate_faulted(BATES)
    small_throat = simulate_faulted(BATES, {'throat_scale': 0.93})
    assert _peak(small_throat, 'pressure') > _peak(base, 'pressure')
    lossy = simulate_faulted(BATES, {'nozzle_efficiency': 0.9})
    assert _peak(lossy, 'thrust') == pytest.approx(0.9 * _peak(base, 'thrust'), rel=0.01)
    assert _peak(lossy, 'pressure') == pytest.approx(_peak(base, 'pressure'))
    fast = simulate_faulted(BATES, {'burn_rate': 1.1})
    assert fast['time'][-1] < base['time'][-1]
    eroding = simulate_faulted(BATES, {'throat_erosion': 1e-10})
    assert eroding['pressure'][-5] < np.interp(eroding['time'][-5], base['time'],
                                               base['pressure'])


def test_inhibitor_failure_only_on_inhibited_segments():
    assert inhibited_segments(BATES) == [0]
    assert faulted_stack(BATES, {'inhibitor_failure': 0})['segments'][0]['inhibitedEnds'] == 0
    assert inhibited_segments({**BATES, 'inhibitedEnds': 0}) == []


def test_misfit_of_a_curve_with_itself_is_zero():
    s = simulate_faulted(BATES)
    t = np.arange(0, s['time'][-1], 0.004)
    meas = {'time': t + 0.37, 'thrust': np.interp(t, s['time'], s['thrust']),
            'pressure': np.interp(t, s['time'], s['pressure'])}
    m = misfit(s, meas)
    assert m['total'] < 0.003
    assert m['shift'] == pytest.approx(-0.37, abs=1e-3)


def test_ignition_time_interpolates():
    t = np.array([0.0, 0.1, 0.2])
    y = np.array([0.0, 0.0, 100.0])
    assert ignition_time(t, y) == pytest.approx(0.105)


def test_finds_a_clean_nozzle_loss():
    true = {'burn_rate': 1.02, 'nozzle_efficiency': 0.88}
    s = simulate_faulted(BATES, true)
    t = np.arange(0, s['time'][-1], 0.005)
    meas = {'time': t, 'thrust': np.interp(t, s['time'], s['thrust']),
            'pressure': np.interp(t, s['time'], s['pressure'])}
    d = diagnose(BATES, meas)
    assert d['verdict'] == 'nozzle_efficiency'
    best = d['ranked'][0]['faults']
    assert best['nozzle_efficiency'] == pytest.approx(0.88, abs=0.02)
    assert d['text']
