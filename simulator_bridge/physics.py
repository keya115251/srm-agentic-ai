"""
Optional physics that openMotor's simulator leaves out or leaves at zero:

* Throat erosion. motorlib already models it (the throat widens at
  erosionCoeff * chamber pressure, m/s per Pa), but every bridge passes 0.
  A wider throat late in the burn drops the pressure, so the curve sags.
* Erosive burning. Fast gas flowing along a port speeds up burning there.
  motorlib computes each grain's peak mass flux G (kg/m^2/s, at the aft
  end of its port) but burns every grain at the pressure-only rate a*P^n.
  Here the rate becomes

      r = a P^n * (1 + k * max(0, G / G_th - 1)),   capped at 4x,

  a threshold model of the kind used in amateur motor simulators: nothing
  below the onset flux G_th, then growing with flux. G is taken from the
  previous time step and applied to the whole grain, so k is an effective
  coefficient that a static fire should calibrate. With it on, the "peak
  mass flux exceeded" alert is dropped: high flux is now modelled instead
  of forbidden (the Mach number alert still applies).

Both stay off unless set, through the SRM_PHYSICS environment variable
(so worker processes inherit it), e.g.

    SRM_PHYSICS="erosive_k=0.5,erosive_g=700,throat_erosion=2e-11"

or set_physics(...). Both keep the exact size scaling the libraries rely on
(simulator_bridge/scaling.py): G does not change when a design is scaled,
and the throat's relative widening over a burn does not either.

label() names the settings; simulator_bridge/provenance.py adds it to the
propellant name, so libraries simulated without them count as stale.
"""
import os

ENV = 'SRM_PHYSICS'
KEYS = {'erosive_k': 0.0, 'erosive_g': 700.0, 'throat_erosion': 0.0}
MAX_EROSIVE_FACTOR = 4.0
MASS_FLUX_ALERT = 'Peak mass flux exceeded configured limit'


def settings() -> dict:
    s = dict(KEYS)
    for part in filter(None, os.environ.get(ENV, '').replace(' ', '').split(',')):
        key, _, value = part.partition('=')
        if key not in KEYS:
            raise ValueError(f"{ENV}: unknown setting {key!r} (known: {', '.join(KEYS)})")
        s[key] = float(value)
    return s


def set_physics(erosive_k=0.0, erosive_g=KEYS['erosive_g'], throat_erosion=0.0) -> None:
    parts = []
    if erosive_k:
        parts += [f'erosive_k={erosive_k:g}', f'erosive_g={erosive_g:g}']
    if throat_erosion:
        parts.append(f'throat_erosion={throat_erosion:g}')
    if parts:
        os.environ[ENV] = ','.join(parts)
    else:
        os.environ.pop(ENV, None)


def erosive_on(s=None) -> bool:
    return (s or settings())['erosive_k'] > 0


def label() -> str:
    """'' with nothing on, else e.g. '+erosive(k=0.5,G=700)+throat(2e-11)'."""
    s = settings()
    out = ''
    if erosive_on(s):
        out += f"+erosive(k={s['erosive_k']:g},G={s['erosive_g']:g})"
    if s['throat_erosion']:
        out += f"+throat({s['throat_erosion']:g})"
    return out


def filter_alerts(alerts):
    """Alerts that still count as problems under the active physics."""
    if not erosive_on():
        return alerts
    return [a for a in alerts if MASS_FLUX_ALERT not in a]


def add_physics_args(parser) -> None:
    parser.add_argument('--erosive-k', type=float, default=None,
                        help='erosive burning coefficient k (0 = off; simulator_bridge/physics.py)')
    parser.add_argument('--erosive-g', type=float, default=KEYS['erosive_g'],
                        help='erosive burning onset mass flux, kg/m^2/s')
    parser.add_argument('--throat-erosion', type=float, default=None,
                        help='throat erosion coefficient, m/s per Pa of chamber pressure')


def apply_physics_args(args) -> None:
    """Sets SRM_PHYSICS from parsed args (before worker pools start); args
    left unset keep whatever the environment already says."""
    if args.erosive_k is None and args.throat_erosion is None:
        return
    s = settings()
    set_physics(args.erosive_k if args.erosive_k is not None else s['erosive_k'],
                args.erosive_g,
                args.throat_erosion if args.throat_erosion is not None else s['throat_erosion'])


BURN_RATE_SCALE_ENV = 'SRM_BURN_RATE_SCALE'


def apply(motor) -> None:
    """Call on a built motorlib Motor (grains, nozzle, propellant, config
    set) right before runSimulation()."""
    # Batch-to-batch burn rate spread for the error bands
    # (design_agent/robustness.py): scales a in every tab, so the rate is
    # that factor faster or slower at every pressure.
    scale = float(os.environ.get(BURN_RATE_SCALE_ENV, 1) or 1)
    if scale != 1:
        tabs = [dict(t, a=t['a'] * scale) for t in motor.propellant.getProperty('tabs')]
        motor.propellant.setProperties({'tabs': tabs})
    s = settings()
    if s['throat_erosion'] and not motor.nozzle.getProperty('erosionCoeff'):
        motor.nozzle.setProperties({'erosionCoeff': s['throat_erosion']})
    if erosive_on(s):
        motor.config.setProperties({'maxMassFlux': 1e9})
        _install_erosive(motor, s['erosive_k'], s['erosive_g'])


def _install_erosive(motor, k, g_th):
    """motorlib's time step burns each grain in order: it checks
    grain.getWebLeft(), calls propellant.getBurnRate(pressure), then
    grain.getPeakMassFlux(). Wrapping those three on this motor's own
    objects tells getBurnRate which grain it is for and that grain's flux
    from the step before."""
    current = {'grain': None}
    for grain in motor.grains:
        grain._srm_flux, grain._srm_factor = 0.0, 1.0
        web_left, peak_flux = grain.getWebLeft, grain.getPeakMassFlux

        def getWebLeft(reg, _g=grain, _f=web_left):
            current['grain'] = _g
            return _f(reg)

        def getPeakMassFlux(*a, _g=grain, _f=peak_flux, **kw):
            flux = _f(*a, **kw)
            _g._srm_flux = flux
            return flux

        grain.getWebLeft, grain.getPeakMassFlux = getWebLeft, getPeakMassFlux

    base_rate = motor.propellant.getBurnRate

    def getBurnRate(pressure):
        rate = base_rate(pressure)
        g = current['grain']
        if g is not None:
            g._srm_factor = (min(1 + k * (g._srm_flux / g_th - 1), MAX_EROSIVE_FACTOR)
                             if g._srm_flux > g_th else 1.0)
            rate *= g._srm_factor
        return rate

    motor.propellant.getBurnRate = getBurnRate

    # motorlib finds the chamber pressure from Kn alone (burn area / throat
    # area, assuming the plain burn rate). Faster burning on part of the
    # surface makes more gas, as if that area were larger: the effective Kn
    # is the burn area weighted by each grain's factor.
    base_pressure = motor.calcIdealPressure

    def calcIdealPressure(regDepth, dThroat, kn=None):
        factors = [getattr(g, '_srm_factor', 1.0) for g in motor.grains]
        if kn is None or max(factors) <= 1.0:
            return base_pressure(regDepth, dThroat, kn)
        areas = [g.getSurfaceAreaAtRegression(r) if g.getWebLeft(r) > 0 else 0.0
                 for g, r in zip(motor.grains, regDepth)]
        total = sum(areas)
        boost = sum(a * f for a, f in zip(areas, factors)) / total if total > 0 else 1.0
        return base_pressure(regDepth, dThroat, kn * boost)

    motor.calcIdealPressure = calcIdealPressure
