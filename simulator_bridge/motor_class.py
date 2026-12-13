"""
Motor impulse classes F to N, and the grain diameter range the design tools
search for them.

Each letter is the standard NAR/Tripoli total-impulse class: F is 40.01 to
80 Ns and every following letter doubles both ends, up to N at 10,240.01 to
20,480 Ns. A class is a target, not a geometry: because motor curves scale
exactly with size (simulator_bridge/scaling.py), any grain shape can be made
into any class by choosing its diameter, so a class only fixes the impulse
window and the search picks the size. --diameter-mm on the design tools
limits the size to the case the team can actually build (e.g. 38 mm).
"""
import math

# Grain OD range covered by default: an 18 mm grain fits a 24 mm F/G case,
# 250 mm is beyond the largest hobby N cases. Kept wide on purpose; restrict
# it per run with --diameter-mm.
DIAMETER_WINDOW = (0.018, 0.25)  # m

_F_LOW = 40.0
CLASSES = {}
for i, letter in enumerate('FGHIJKLMN'):
    lo = _F_LOW * 2 ** i
    CLASSES[letter] = (lo, 2 * lo)


def impulse_window(letter: str):
    """(min, max] total impulse in Ns for a class letter, e.g. 'H'."""
    letter = letter.strip().upper()
    if letter not in CLASSES:
        raise ValueError(f"motor class {letter!r} not covered; use one of {''.join(CLASSES)}")
    return CLASSES[letter]


def class_of(impulse: float) -> str:
    """Class letter for a total impulse, or '<F' / '>N' outside F to N."""
    for letter, (lo, hi) in CLASSES.items():
        if lo < impulse <= hi:
            return letter
    return '<F' if impulse <= _F_LOW else '>N'


def class_target(letter: str) -> float:
    """A single impulse to aim at for a class: the geometric middle of its
    window (e.g. H -> 226 Ns), so the result sits well inside the class."""
    lo, hi = impulse_window(letter)
    return math.sqrt(lo * hi)


def add_class_args(parser):
    g = parser.add_argument_group('motor class and size')
    g.add_argument('--motor-class', default=None, choices=list(CLASSES),
                   help='impulse class F to N; the result must land inside it')
    g.add_argument('--diameter-mm', nargs=2, type=float, metavar=('MIN', 'MAX'),
                   default=[v * 1000 for v in DIAMETER_WINDOW],
                   help='grain diameter range to search (e.g. 30 36 for a 38 mm case)')


def diameter_window_from_args(args):
    return tuple(v / 1000 for v in args.diameter_mm)
