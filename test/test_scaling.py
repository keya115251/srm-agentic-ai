"""
Checks that motor curves are exactly self-similar in size (the basis of the
F to N coverage), that the scaled surrogate predict() follows the same law,
that motor classes are the standard impulse windows, and that an
interrupted LHS sweep resumes where it stopped. Needs openMotor's motorlib
on PYTHONPATH (skipped otherwise). Run with: python -m pytest test/
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
pytest.importorskip('motorlib')

from simulator_bridge.motor_class import class_of, class_target, impulse_window
from simulator_bridge.scaling import scale_params, scale_summary
from simulator_bridge.stack_motor import run_stack_sim
from simulator_bridge.star_motor import run_star_sim

STACK = {'diameter': 0.08, 'throat': 0.016, 'exit': 0.032, 'segments': [
    {'type': 'Finocyl', 'length': 0.07, 'coreDiameter': 0.03, 'numFins': 6,
     'finWidth': 0.005, 'finLength': 0.012},
    {'type': 'Star', 'length': 0.06, 'numPoints': 5, 'pointLength': 0.028, 'pointWidth': 0.02},
    {'type': 'BATES', 'length': 0.09, 'coreDiameter': 0.04}]}


@pytest.mark.parametrize('s', [0.25, 0.5, 2.5])
def test_curves_are_self_similar_in_size(s):
    base = run_stack_sim(STACK)
    big = run_stack_sim(scale_params(STACK, s))
    expected = scale_summary(base, s)
    assert big['time'] == pytest.approx(expected['time'], rel=1e-9)
    assert big['thrust'] == pytest.approx(expected['thrust'], rel=1e-9, abs=1e-9)
    assert big['total_impulse'] == pytest.approx(expected['total_impulse'], rel=1e-9)
    assert big['peak_pressure'] == pytest.approx(base['peak_pressure'], rel=1e-9)
    assert big['alerts'] == base['alerts']


def test_surrogate_predictions_scale_like_the_simulator():
    from surrogate.star_surrogate import predict
    p = {'diameter': 0.02, 'length': 0.03, 'numPoints': 5, 'pointLength': 0.007,
         'pointWidth': 0.005, 'throat': 0.003, 'exit': 0.006}
    a, b = predict(p), predict(scale_params(p, 1.5))
    assert b['total_impulse'] == pytest.approx(a['total_impulse'] * 1.5 ** 3, rel=1e-9)
    assert b['peak_thrust'] == pytest.approx(a['peak_thrust'] * 1.5 ** 2, rel=1e-9)
    assert b['peak_pressure'] == pytest.approx(a['peak_pressure'], rel=1e-9)


def test_motor_classes():
    assert impulse_window('F') == (40.0, 80.0)
    assert impulse_window('n') == (10240.0, 20480.0)
    assert class_of(160.0) == 'G' and class_of(160.5) == 'H'
    assert class_of(10) == '<F' and class_of(30000) == '>N'
    assert class_of(class_target('K')) == 'K'


def test_sweep_resumes_after_a_stop(tmp_path):
    out = str(tmp_path / 'star.csv')
    env = {**os.environ, 'PYTHONWARNINGS': 'ignore'}
    cmd = [sys.executable, os.path.join(ROOT, 'scripts', 'generate_sweep_data_lhs.py'),
           '--grain', 'star', '--n', '6', '--seed', '1', '--workers', '2', '--out', out]
    subprocess.run(cmd, check=True, env=env, capture_output=True)
    with open(out, newline='') as f:
        full = {r['sample_id']: r for r in csv.DictReader(f)}

    # Simulate a stop mid-write: drop two rows, cut the last line in half,
    # and leave a curve whose row never got written.
    with open(out, newline='') as f:
        lines = f.readlines()
    with open(out, 'w', newline='') as f:
        f.writelines(lines[:4])
        f.write(lines[4][:20])
    meta = out.replace('.csv', '_meta.json')
    with open(meta) as f:
        m = json.load(f)
    m['complete'] = False
    with open(meta, 'w') as f:
        json.dump(m, f)

    r = subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
    assert 'resuming: 3 already done' in r.stdout
    with open(out, newline='') as f:
        again = {r['sample_id']: r for r in csv.DictReader(f)}
    assert set(again) == set(full)
    for sid in full:
        assert float(again[sid]['total_impulse']) == pytest.approx(float(full[sid]['total_impulse']))
    with open(out.replace('.csv', '_curves.jsonl')) as f:
        ids = [json.loads(l)['sample_id'] for l in f]
    assert sorted(ids) == sorted(int(s) for s, r in full.items() if r['success'] == 'True')
    assert json.load(open(meta))['complete'] is True
