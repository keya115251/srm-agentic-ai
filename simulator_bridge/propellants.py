"""
Propellant choice. The simulator's propellant is an input, picked by name:
--propellant on match_curve.py, the sweep and stack-library generators,
regenerate_all.py and run_benchmark.py. It is held in the environment
variable SRM_PROPELLANT, so worker processes started afterwards use it too;
every simulator wrapper reads it through active_propellant().

Available propellants:
  KNSB, KNSU        this repo's entries (simulator_bridge/common.py)
  KNDX, the MIT and RCS formulations
                    openMotor's built-in library (uilib/defaults.py), read
                    from the openMotor checkout motorlib is imported from, so
                    the values are openMotor's own and are not copied here.
                    Names drop the source prefix and use dashes:
                    'Nakka - KNDX' -> 'KNDX', 'RCS - Blue Thunder' ->
                    'RCS-Blue-Thunder'.

Every entry's lowest pressure band is extended down to 0 Pa, as for KNSB
(common.py): below its lowest band motorlib already uses the nearest one, so
curves do not change, but the tail-off would otherwise raise a pressure-range
alert on every design.

Each propellant has its own design library (LHS sweeps and stack library)
in library_dir(): data/raw for KNSB, data/raw/propellants/<name> for the
rest. With no library, the matcher re-simulates the best KNSB library
designs with the chosen propellant, which works but searches less widely.
"""
import ast
import copy
import functools
import os
import re

from simulator_bridge.common import KNSB_PROPELLANT, KNSU_PROPELLANT

ENV = 'SRM_PROPELLANT'
DEFAULT = 'KNSB'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _short_name(name: str) -> str:
    if name.startswith('Nakka - '):
        name = name[len('Nakka - '):]
    return re.sub(r'[^A-Za-z0-9]+', '-', name).strip('-')


def _openmotor_defaults() -> list:
    """The propellant dicts in openMotor's uilib/defaults.py, read without
    importing uilib (which needs Qt)."""
    import motorlib
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(motorlib.__file__))),
                        'uilib', 'defaults.py')
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        tree = ast.parse(f.read())
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                continue
            if isinstance(value, dict) and 'tabs' in value and 'density' in value:
                out.append(value)
    return out


def _from_zero(props: dict) -> dict:
    props = copy.deepcopy(props)
    tabs = sorted(props['tabs'], key=lambda t: t['minPressure'])
    tabs[0]['minPressure'] = 0
    props['tabs'] = tabs
    return props


@functools.lru_cache(maxsize=1)
def propellants() -> dict:
    """{name: motorlib propellant properties}."""
    out = {'KNSB': KNSB_PROPELLANT, 'KNSU': KNSU_PROPELLANT}
    for p in _openmotor_defaults():
        name = _short_name(p['name'])
        if name not in out:
            out[name] = _from_zero({**p, 'name': name})
    return out


def resolve(name: str) -> str:
    """Case- and punctuation-insensitive lookup: 'blue thunder' and
    'rcs_blue_thunder' both find 'RCS-Blue-Thunder'."""
    key = re.sub(r'[^a-z0-9]', '', name.lower())
    names = list(propellants())
    norm = {n: re.sub(r'[^a-z0-9]', '', n.lower()) for n in names}
    bare = {n: re.sub(r'^(rcs|mit)', '', v) for n, v in norm.items()}  # without the maker
    exact = ([n for n in names if norm[n] == key]
             or [n for n in names if bare[n] == key])
    partial = [n for n in names if key and key in norm[n]]
    found = exact or partial
    if len(found) != 1:
        raise ValueError(f"propellant {name!r} {'is ambiguous' if found else 'not found'}; "
                         f"choose one of: {', '.join(names)}")
    return found[0]


def active_name() -> str:
    return resolve(os.environ.get(ENV, DEFAULT))


def active_propellant() -> dict:
    return propellants()[active_name()]


def set_propellant(name: str) -> str:
    """Selects the propellant for this process and any started after."""
    name = resolve(name)
    os.environ[ENV] = name
    return name


def library_dir(name: str = None) -> str:
    """Where a propellant's design libraries live. With optional physics on
    (simulator_bridge/physics.py) and no name given, a separate folder, so
    those libraries never overwrite the plain ones."""
    raw = os.path.join(ROOT, 'data', 'raw')
    if name is None:
        from simulator_bridge import physics
        if physics.label():
            return os.path.join(raw, 'physics', active_name() + physics.label())
    name = name or active_name()
    return raw if name == DEFAULT else os.path.join(raw, 'propellants', name)


def add_propellant_arg(parser, multiple: bool = False):
    parser.add_argument('--propellant', default=None, nargs='+' if multiple else None,
                        help=f"simulator propellant (default {DEFAULT})"
                             + ('; several to compare them' if multiple else '')
                             + f"; one of: {', '.join(propellants())}")


def apply_propellant_arg(args) -> str:
    """Selects args.propellant (the first one, if several were given)."""
    p = args.propellant
    if isinstance(p, (list, tuple)):
        p = p[0] if p else None
    return set_propellant(p) if p else active_name()
