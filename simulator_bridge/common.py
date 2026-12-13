"""
Shared constants used by every grain-type wrapper in simulator_bridge/
(bates_motor.py, finocyl_motor.py, and future ones). Centralized here so
propellant properties and safety-threshold defaults don't drift between
wrappers as more grain types get added.
"""

# KNSB propellant properties (65/35 potassium nitrate / sorbitol), the
# propellant used in the slides, the thesis and the mech team's build.
# Source: Richard Nakka's KNSB strand-burner burn-rate fit
# (nakka-rocketry.net/bntest.html, Table 2), taken exactly as openMotor
# ships it in its propellant library ("Nakka - KNSB", uilib/defaults.py),
# i.e. already converted to SI (r in m/s, P in Pa) and the same entry the
# mech team's OpenMotor GUI runs use. KNSB is a "mesa" propellant: the
# exponent n changes sign across the five pressure bands, so one a/n pair
# cannot describe it. Combustion properties (T = 1520 K, M = 39.9 g/mol,
# k = 1.1361) and density (1750 kg/m^3, about 95% of Nakka's ideal
# 1841 kg/m^3 for cast KNSB) are also openMotor's library values.
# One change from the library entry: the first band starts at 0 Pa instead of
# Nakka's lowest test point, 103 kPa. Below a band motorlib already uses the
# nearest one, so the curves are identical; the change only stops the last
# tail-off timestep (chamber pressure falling through ~30 kPa) from raising
# "Chamber pressure deviated from propellant's entered ranges" on every
# design, which would flag them all. Pressures above the top band (10.67 MPa)
# still raise it.
# The previous default was Nakka's KNSU; it is kept as KNSU_PROPELLANT for
# comparison runs. Swap the propellant via a `propellant_props` argument on
# any wrapper's run_*_sim() function.
_KNSB_COMBUSTION = {'t': 1520.0, 'm': 39.9, 'k': 1.1361}
KNSB_PROPELLANT = {
    'name': 'KNSB',
    'density': 1750,
    'tabs': [
        {'minPressure': 0, 'maxPressure': 806715,
         'a': 1.9253259619746373e-06, 'n': 0.625, **_KNSB_COMBUSTION},
        {'minPressure': 806715, 'maxPressure': 1503110,
         'a': 0.6656608561590813, 'n': -0.313, **_KNSB_COMBUSTION},
        {'minPressure': 1503110, 'maxPressure': 3792250,
         'a': 0.009528121181782798, 'n': -0.0145, **_KNSB_COMBUSTION},
        {'minPressure': 3792250, 'maxPressure': 7032900,
         'a': 2.709667768835332e-06, 'n': 0.5245, **_KNSB_COMBUSTION},
        {'minPressure': 7032900, 'maxPressure': 10673460,
         'a': 0.00417677261069904, 'n': 0.059, **_KNSB_COMBUSTION},
    ]
}

# Nakka's KNSU constants (a/n/k/t/m); density cross-checked against the mech
# team's OpenMotor library entry ("Nakka - KNSU": 0.065029 lb/in^3). This was
# the simulator's propellant until the switch to KNSB; every surrogate and
# LHS sweep generated before that switch was simulated with it.
KNSU_PROPELLANT = {
    'name': 'KNSU',
    'density': 1800,
    'tabs': [
        {'minPressure': 0, 'maxPressure': 7e7, 'a': 0.000101, 'n': 0.319,
         't': 1720, 'm': 41.98, 'k': 1.133}
    ]
}

DEFAULT_PROPELLANT = KNSB_PROPELLANT


# Number of inhibited (non-burning) grain ends -> motorlib's inhibitedEnds.
# A single grain burns the same whichever end is inhibited, so 1 is 'Top'.
INHIBITED_ENDS = {0: 'Neither', 1: 'Top', 2: 'Both'}

# The GUI's actual default config values, taken directly from openMotor's
# uilib/defaults.py (DEFAULT_PREFERENCES['general']). motorlib.Motor.config
# properties default their `.value` to their *minimum* allowed value unless
# explicitly set - which for most of these silently produces nonphysical
# behavior rather than an error:
#   - maxPressure/maxMassFlux/maxMachNumber/minPortThroat/
#     flowSeparationWarnPercent defaulting to 0 makes every simulation trip
#     every safety alert regardless of geometry (found first, see git history).
#   - ambPressure defaulting to ~0 (near-vacuum, its FloatProperty minimum of
#     0.0001 Pa) instead of sea-level (101325 Pa) silently inflates the
#     nozzle's pressure-thrust term, overstating thrust/impulse by ~15-20%
#     with NO warning or alert - found by cross-checking against the mech
#     team's real OpenMotor GUI runs, where Kn and chamber pressure matched
#     almost exactly but thrust/impulse did not.
# All keys below are included for completeness, even ones whose default
# happens to equal motorlib's own minimum, so nothing is silently assumed
# again.
DEFAULT_MOTOR_CONFIG = {
    'maxPressure': 1500 * 6895,       # 1500 psi -> Pa
    'maxMassFlux': 2 / 0.001422,      # matches GUI's internal unit conversion
    'maxMachNumber': 0.7,
    'minPortThroat': 2,
    'flowSeparationWarnPercent': 0.05,
    'burnoutWebThres': 0.001 / 39.37, # = motorlib's own minimum; included for completeness
    'burnoutThrustThres': 0.1,        # percent of peak thrust that counts as burnout
    'timestep': 0.03,                 # seconds
    'ambPressure': 101325,            # Pa (sea level) - see note above; this was the
                                       # silent bug behind our thrust/impulse mismatch
    'mapDim': 750,                    # grain-map grid resolution
    'sepPressureRatio': 0.4,          # Summerfield criteria flow-separation ratio
}


# --- Size scaling ---
# With every length of a motor (grain, nozzle) multiplied by s, motorlib's
# curves are exactly self-similar: chamber pressure, Kn and mass flux are
# unchanged, time scales by s and thrust by s^2 (so impulse by s^3), as long
# as the two length/time settings below scale with the motor too. Checked to
# machine precision for a three-segment stack between 0.25x and 2.5x
# (test/test_scaling.py). That is what lets one set of sweeps and surrogates,
# simulated at 60-100 mm, cover every motor class from F to N
# (simulator_bridge/scaling.py).
#   - timestep: 0.03 s at 80 mm, as before, so the number of steps per burn
#     is the same at every size (a 20 mm F motor would otherwise get only a
#     handful of points, a 200 mm one needlessly many).
#   - burnoutWebThres: a grain counts as burned out when less web than this
#     is left. motorlib will not accept less than 0.001 in (2.54e-5 m), so it
#     is set to that minimum at the smallest motor in the F-N range (18 mm)
#     and scaled up from there: 0.113 mm at 80 mm instead of the GUI's
#     0.0254 mm, which can end a burn one timestep sooner (about 1% of
#     impulse on a BATES test case, 0% on a star).
REFERENCE_DIAMETER = 0.08       # m, where timestep is 0.03 s
SMALLEST_DIAMETER = 0.018       # m, where burnoutWebThres is motorlib's minimum
_MIN_WEB_THRES = 0.001 / 39.37  # m, motorlib's FloatProperty minimum


def motor_config_for(diameter: float) -> dict:
    """DEFAULT_MOTOR_CONFIG with timestep and burnoutWebThres scaled to the
    grain diameter (see above). Every wrapper uses this."""
    return {**DEFAULT_MOTOR_CONFIG,
            'timestep': DEFAULT_MOTOR_CONFIG['timestep'] * diameter / REFERENCE_DIAMETER,
            'burnoutWebThres': max(_MIN_WEB_THRES,
                                   _MIN_WEB_THRES * diameter / SMALLEST_DIAMETER)}
