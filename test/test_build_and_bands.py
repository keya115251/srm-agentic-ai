"""Buildable sizes, error bands and hardware sizing."""
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from design_agent import buildable, robustness  # noqa: E402
from design_agent.match_curve import GrainSpace  # noqa: E402
from design_agent.rocket import propellant_volume  # noqa: E402
from simulator_bridge import physics  # noqa: E402
from simulator_bridge.bates_motor import run_bates_sim  # noqa: E402
from structural_tools.casing import SCALED_DEFAULT_CASE, check_structure  # noqa: E402
from structural_tools.hardware import size_hardware  # noqa: E402

BATES = {'diameter': 0.06137, 'length': 0.1213, 'coreDiameter': 0.02171, 'throat': 0.01787,
         'exit': 0.03574, 'inhibitedEnds': 0}
STACK = {'diameter': 0.06137, 'throat': 0.02088, 'exit': 0.0503, 'segments': [
    {'type': 'EndBurner', 'length': 0.0812},
    {'type': 'Finocyl', 'length': 0.1369, 'coreDiameter': 0.0336, 'numFins': 6,
     'finWidth': 0.0065, 'finLength': 0.0036, 'inhibitedEnds': 2}]}


def test_snap_rounds_to_makeable_sizes():
    s = buildable.snap(BATES)
    assert s['diameter'] == pytest.approx(0.0615)
    assert s['length'] == pytest.approx(0.121)
    assert s['coreDiameter'] == pytest.approx(0.0215)
    assert s['throat'] == pytest.approx(0.018)    # 0.5 mm steps above 13 mm
    assert buildable.drill(0.01087) == pytest.approx(0.0109)  # 0.1 mm below
    assert s['inhibitedEnds'] == 0
    st = buildable.snap(STACK)
    assert st['segments'][1]['finWidth'] == pytest.approx(0.0065)
    assert st['segments'][1]['numFins'] == 6
    assert buildable.drill(0.0153) == pytest.approx(0.0155)  # 0.5 mm above 13 mm


def test_catalogue_diameter_keeps_volume():
    spec = buildable.BuildSpec(grain_diameters=(0.054, 0.075), core_rods=(0.016, 0.019))
    for v in buildable.variants(BATES, spec):
        assert v['diameter'] in (0.054, 0.075)
        assert v['coreDiameter'] in (0.016, 0.019)
        assert propellant_volume(v) == pytest.approx(propellant_volume(BATES), rel=0.15)


def test_burn_rate_scale_changes_burn_time(monkeypatch):
    base = run_bates_sim(BATES)
    monkeypatch.setenv(physics.BURN_RATE_SCALE_ENV, '1.1')
    fast = run_bates_sim(BATES)
    assert fast['time'][-1] < base['time'][-1]


def test_error_bands_cover_the_nominal_design():
    runs = robustness.monte_carlo(GrainSpace('BATES'), BATES, n=12, seed=1)
    s = robustness.summarize(runs)
    nominal = run_bates_sim(BATES)
    impulse = np.trapezoid(nominal['thrust'], nominal['time'])
    assert s['n'] == 12
    assert s['impulse']['p5'] <= impulse * 1.02 and s['impulse']['p95'] >= impulse * 0.98
    assert s['impulse']['p95'] > s['impulse']['p5']
    assert physics.BURN_RATE_SCALE_ENV not in os.environ


def test_sized_wall_passes_the_case_checks_and_grows_with_pressure():
    d = 0.075
    lo, hi = size_hardware(d, 0.4, 3e6), size_hardware(d, 0.4, 9e6)
    assert hi['wall'][0] > lo['wall'][0] and hi['mass'][0] > lo['mass'][0]
    spec = replace(SCALED_DEFAULT_CASE.for_diameter(d), wall_thickness=hi['wall'][0],
                   bulkhead_thickness=hi['bulkhead'][0])
    r = check_structure({'diameter': d, 'throat': 0.015}, 9e6, spec)
    assert not [f for f in r['failed'] if f != 'bolt_shear']
