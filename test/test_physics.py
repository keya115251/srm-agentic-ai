"""Optional erosive burning and throat erosion (simulator_bridge/physics.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator_bridge import physics  # noqa: E402
from simulator_bridge.bates_motor import run_bates_sim  # noqa: E402
from simulator_bridge.scaling import scale_params  # noqa: E402

# a long, narrow-port BATES grain: high mass flux early in the burn
LONG = {'diameter': 0.05, 'length': 0.40, 'coreDiameter': 0.018, 'throat': 0.013,
        'exit': 0.03, 'inhibitedEnds': 0}


@pytest.fixture
def phys(monkeypatch):
    def use(env):
        monkeypatch.setenv(physics.ENV, env)
        return run_bates_sim(LONG)
    return use


def _impulse(r):
    return np.trapezoid(r['thrust'], r['time'])


def test_off_by_default(phys):
    plain = phys('')
    assert physics.label() == ''
    assert phys('erosive_k=0')['thrust'] == plain['thrust']


def test_erosive_burning_raises_early_thrust_and_keeps_impulse(phys):
    plain, ero = phys(''), phys('erosive_k=0.3,erosive_g=700')
    early = lambda r: np.interp(0.05 * r['time'][-1], r['time'], r['thrust'])  # noqa: E731
    assert early(ero) > 1.2 * early(plain)
    assert ero['time'][-1] < plain['time'][-1]
    # same propellant burned: impulse within a few percent
    assert _impulse(ero) == pytest.approx(_impulse(plain), rel=0.05)
    assert physics.label() == '+erosive(k=0.3,G=700)'


def test_throat_erosion_lowers_late_thrust(phys):
    plain, worn = phys(''), phys('throat_erosion=5e-11')
    late = lambda r: np.interp(0.95 * r['time'][-1], r['time'], r['thrust'])  # noqa: E731
    assert late(worn) < 0.95 * late(plain)


def test_physics_keeps_size_scaling(phys, monkeypatch):
    monkeypatch.setenv(physics.ENV, 'erosive_k=0.3,erosive_g=700,throat_erosion=5e-11')
    a, b = run_bates_sim(LONG), run_bates_sim(scale_params(LONG, 1.5))
    assert b['time'][-1] == pytest.approx(1.5 * a['time'][-1], rel=0.03)
    assert _impulse(b) == pytest.approx(1.5 ** 3 * _impulse(a), rel=0.03)


def test_mass_flux_alert_dropped_only_with_erosive(monkeypatch):
    alerts = [physics.MASS_FLUX_ALERT, 'Max pressure exceeded configured limit']
    monkeypatch.delenv(physics.ENV, raising=False)
    assert physics.filter_alerts(alerts) == alerts
    monkeypatch.setenv(physics.ENV, 'erosive_k=0.3')
    assert physics.filter_alerts(alerts) == alerts[1:]
    with pytest.raises(ValueError):
        monkeypatch.setenv(physics.ENV, 'bogus=1')
        physics.settings()
