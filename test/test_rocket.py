"""Flight model and rocket-first design."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from design_agent.rocket import N_SHAPE, fly, propellant_volume  # noqa: E402


def test_flight_matches_hand_calculation():
    # 1 kg, no drag, 100 N for 1 s: burnout speed (100 - g) * 1, then coast
    r = {'dry_mass': 1.0, 'body_diameter': 0.05, 'cd': 0.0, 'rail_length': 1.0}
    out = fly(r, 1.0, 100.0, np.ones(N_SHAPE), 1e-9, dt=0.001)
    v = 100 - 9.80665
    assert out['burnout_speed'][0] == pytest.approx(v, rel=1e-3)
    assert out['apogee'][0] == pytest.approx(v / 2 + v * v / (2 * 9.80665), rel=2e-3)
    assert out['rail_speed'][0] == pytest.approx(math.sqrt(2 * v * 1.0), rel=1e-2)


def test_drag_and_weight_lower_apogee():
    r = {'dry_mass': 1.0, 'body_diameter': 0.05, 'cd': 0.0, 'rail_length': 1.0}
    base = fly(r, 1.0, 100.0, np.ones(N_SHAPE), 1e-9)['apogee'][0]
    assert fly({**r, 'cd': 0.5}, 1.0, 100.0, np.ones(N_SHAPE), 1e-9)['apogee'][0] < base
    assert fly(r, 1.0, 100.0, np.ones(N_SHAPE), 0.3)['apogee'][0] < base
    # too weak to lift off
    assert fly(r, 1.0, 5.0, np.ones(N_SHAPE), 1e-9)['apogee'][0] == 0


def test_propellant_volume():
    d, core, length = 0.05, 0.02, 0.1
    assert propellant_volume({'diameter': d, 'coreDiameter': core, 'length': length}) == \
        pytest.approx(math.pi / 4 * (d * d - core * core) * length)
    stack = {'diameter': d, 'segments': [{'type': 'EndBurner', 'length': 0.1},
                                         {'type': 'BATES', 'length': 0.1, 'coreDiameter': core}]}
    assert propellant_volume(stack) == pytest.approx(
        math.pi / 4 * d * d * 0.1 + math.pi / 4 * (d * d - core * core) * 0.1)
