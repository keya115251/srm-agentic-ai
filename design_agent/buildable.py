"""
Buildable designs: the search returns sizes like a 61.37 mm grain and a
17.87 mm throat. This snaps a design to sizes the team can buy or make, so
the curve shown is the curve of the motor that gets built:

  grain diameter  the nearest size from --grain-diameters-mm (e.g. what fits
                  the case tubes on hand), else rounded to --diameter-step-mm
  core diameters  the nearest core rod from --core-rods-mm, else
                  --core-step-mm
  throat          a drill size: 0.1 mm steps up to 13 mm, 0.5 mm above
                  (--throat-step-mm overrides)
  exit            --exit-step-mm
  lengths         --length-step-mm (grain and segment lengths)
  fins, points    --feature-step-mm

When the diameter moves to a catalogue size, the grain lengths are changed
so the propellant volume (and so the impulse) stays about the same:
radial sizes scale with the diameter, lengths with 1/diameter^2. The two
nearest catalogue diameters are both tried. The matcher then re-simulates
every variant and keeps the best; nothing here is assumed to match until
the simulator says so.
"""
from dataclasses import dataclass

from simulator_bridge.scaling import scale_params

LENGTH_KEYS = {'length', 'finocylLength', 'batesLength'}
CORE_KEYS = {'coreDiameter', 'finocylCoreDiameter', 'batesCoreDiameter'}
FEATURE_KEYS = {'finWidth', 'finLength', 'pointLength', 'pointWidth'}
INT_KEYS = {'numFins', 'numPoints', 'inhibitedEnds'}


@dataclass(frozen=True)
class BuildSpec:
    grain_diameters: tuple = ()       # m; empty = round to diameter_step
    diameter_step: float = 0.5e-3
    core_rods: tuple = ()             # m; empty = round to core_step
    core_step: float = 0.5e-3
    throat_step: float = None         # None = drill sizes
    exit_step: float = 0.5e-3
    length_step: float = 1e-3
    feature_step: float = 0.5e-3


def _round(v, step):
    return round(round(v / step) * step, 9)


def _nearest(v, options):
    return min(options, key=lambda o: abs(o - v))


def drill(v):
    return _round(v, 0.1e-3 if v <= 13e-3 else 0.5e-3)


def snap(params: dict, spec: BuildSpec = BuildSpec()) -> dict:
    """Every size of a design rounded to something makeable (the diameter
    too, if it is not already a catalogue size)."""
    def one(k, v):
        if k in INT_KEYS or not isinstance(v, float):
            return v
        if k == 'diameter':
            return (_nearest(v, spec.grain_diameters) if spec.grain_diameters
                    else _round(v, spec.diameter_step))
        if k in LENGTH_KEYS:
            return max(_round(v, spec.length_step), spec.length_step)
        if k in CORE_KEYS:
            return _nearest(v, spec.core_rods) if spec.core_rods else _round(v, spec.core_step)
        if k == 'throat':
            return _round(v, spec.throat_step) if spec.throat_step else drill(v)
        if k == 'exit':
            return _round(v, spec.exit_step)
        if k in FEATURE_KEYS:
            return max(_round(v, spec.feature_step), spec.feature_step)
        return v

    out = {k: one(k, v) for k, v in params.items() if k != 'segments'}
    if 'segments' in params:
        out['segments'] = [{k: one(k, v) for k, v in seg.items()} for seg in params['segments']]
    return out


def _stretch_lengths(params, factor):
    out = {k: v * factor if k in LENGTH_KEYS else v for k, v in params.items()
           if k != 'segments'}
    if 'segments' in params:
        out['segments'] = [{k: v * factor if k == 'length' else v for k, v in s.items()}
                           for s in params['segments']]
    return out


def variants(params: dict, spec: BuildSpec = BuildSpec()) -> list:
    """Buildable versions of a design to simulate: with a diameter
    catalogue, one per nearest catalogue size (radial sizes scaled to it,
    lengths stretched to keep the volume); else the design rounded."""
    if not spec.grain_diameters:
        return [snap(params, spec)]
    d = params['diameter']
    near = sorted(spec.grain_diameters, key=lambda o: abs(o - d))[:2]
    out = []
    for dc in near:
        s = dc / d
        moved = _stretch_lengths(scale_params(params, s), 1 / s ** 3)
        moved['diameter'] = dc
        out.append(snap(moved, spec))
    return out


def add_build_args(parser):
    g = parser.add_argument_group('buildable sizes (design_agent/buildable.py)')
    g.add_argument('--no-buildable', action='store_true',
                   help='skip snapping the final designs to buildable sizes')
    g.add_argument('--grain-diameters-mm', type=float, nargs='+', default=None,
                   help='grain diameters you can make (e.g. what fits your case tubes)')
    g.add_argument('--diameter-step-mm', type=float, default=0.5)
    g.add_argument('--core-rods-mm', type=float, nargs='+', default=None,
                   help='core rod / mandrel diameters on hand')
    g.add_argument('--core-step-mm', type=float, default=0.5)
    g.add_argument('--throat-step-mm', type=float, default=None,
                   help='default: drill sizes (0.1 mm to 13 mm, then 0.5 mm)')
    g.add_argument('--exit-step-mm', type=float, default=0.5)
    g.add_argument('--length-step-mm', type=float, default=1.0)
    g.add_argument('--feature-step-mm', type=float, default=0.5,
                   help='fin and star point sizes')


def build_spec_from_args(args):
    if getattr(args, 'no_buildable', False):
        return None
    mm = lambda v: v / 1000  # noqa: E731
    return BuildSpec(
        grain_diameters=tuple(map(mm, args.grain_diameters_mm or ())),
        diameter_step=mm(args.diameter_step_mm),
        core_rods=tuple(map(mm, args.core_rods_mm or ())), core_step=mm(args.core_step_mm),
        throat_step=mm(args.throat_step_mm) if args.throat_step_mm else None,
        exit_step=mm(args.exit_step_mm), length_step=mm(args.length_step_mm),
        feature_step=mm(args.feature_step_mm))
