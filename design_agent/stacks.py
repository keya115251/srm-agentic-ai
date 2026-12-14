"""
Search space for mixed grain stacks (simulator_bridge/stack_motor.py): one
motor made of grain segments of different types stacked in one case, e.g.
'Finocyl-BATES' or 'Star-BATES-Finocyl' (head end first).

A layout (the ordered list of segment types) is fixed for a search; the
optimizer vector holds the shared dimensions and then each segment's own:

    shared:   diameter, throat/diameter, exit/throat ratio
    BATES:    L/D, core fraction of diameter
    Finocyl:  L/D, core fraction, numFins, fin length and width fractions
    Star:     L/D, numPoints, point length and width fractions
    EndBurner: L/D (head end only; burns on its aft face, no ends to inhibit)

BATES, Finocyl and Star segments also have a number of inhibited ends.

The fractions and their bounds are the single-grain generators' own
(scripts/generate_sweep_data_*.py), so a segment covers the same geometry
its single-grain counterpart does. Every length is a ratio to the diameter,
so the shape is independent of size and simulator_bridge/scaling.py can move
a stack to any motor class exactly. The envelope (diameter range, segment
L/D, total L/D, throat/D, exit ratio) is a StackEnvelope, set from the
command line with add_envelope_args() and motor_class.add_class_args()'s
--diameter-mm, so a 38 mm case is a flag change rather than a code change.
If the segments sum past the envelope's max_total_l_d, they are all scaled
down by the same factor.

There is no stack surrogate: there are too many layouts to train one per
layout, so stacks are searched on the real simulator only.
"""
import argparse
import itertools
import math
import os
import sys
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.generate_sweep_data_finocyl as finocyl_gen
import scripts.generate_sweep_data_random as bates_gen
import scripts.generate_sweep_data_star as star_gen
from simulator_bridge.motor_class import DIAMETER_WINDOW
from simulator_bridge.stack_motor import SEGMENT_TYPES, run_stack_sim

STACK_PREFIX = 'Stack '


@dataclass(frozen=True)
class StackEnvelope:
    """Stack envelope, every length relative to the grain diameter. The
    diameter range defaults to the full F to N range; the ratios span the
    single-grain sweeps' (throat/D 0.10 to 0.37 covers the single-grain and
    hybrid sweeps, exit ratio 1.2 to 3.5 both) and segments from half a
    diameter to 3 diameters long, at most 10 diameters in all (long, thin
    multi-grain motors such as the 54 x 492 mm K950 are about 9)."""
    diameter: Tuple[float, float] = DIAMETER_WINDOW
    segment_l_d: Tuple[float, float] = (0.5, 3.0)
    max_total_l_d: float = 10.0
    throat_frac: Tuple[float, float] = (0.10, 0.37)
    exit_ratio: Tuple[float, float] = (1.2, 3.5)
    # An end burner burns only its cross-section, so it needs a much smaller
    # throat for the same pressure: layouts with one use this lower bound.
    end_burner_throat_min: float = 0.04
    end_burner_l_d: Tuple[float, float] = (0.5, 6.0)


DEFAULT_ENVELOPE = StackEnvelope()


def _int_bounds(b):
    return (b[0], b[1] + 1 - 1e-9)


def segment_dims(seg_type: str, env: StackEnvelope) -> List[Tuple[str, Tuple[float, float]]]:
    """The segment's own dimensions; for every type but EndBurner the last
    is its number of inhibited ends (0-2)."""
    if seg_type == 'EndBurner':
        return [('l_d', env.end_burner_l_d)]
    return _shape_dims(seg_type, env) + [('inhibitedEnds', _int_bounds((0, 2)))]


def _shape_dims(seg_type: str, env: StackEnvelope) -> List[Tuple[str, Tuple[float, float]]]:
    if seg_type == 'BATES':
        return [('l_d', env.segment_l_d),
                ('core_frac', bates_gen.CORE_DIAMETER_FRAC_BOUNDS)]
    if seg_type == 'Finocyl':
        return [('l_d', env.segment_l_d),
                ('core_frac', finocyl_gen.CORE_DIAMETER_FRAC_BOUNDS),
                ('numFins', _int_bounds(finocyl_gen.NUM_FINS_BOUNDS)),
                ('fin_l_frac', finocyl_gen.FIN_LENGTH_FRAC_BOUNDS),
                ('fin_w_frac', finocyl_gen.FIN_WIDTH_FRAC_BOUNDS)]
    if seg_type == 'Star':
        return [('l_d', env.segment_l_d),
                ('numPoints', _int_bounds(star_gen.NUM_POINTS_BOUNDS)),
                ('pl_frac', star_gen.POINT_LENGTH_FRAC_BOUNDS),
                ('pw_frac', star_gen.POINT_WIDTH_FRAC_BOUNDS)]
    raise ValueError(f"unknown segment type {seg_type!r}; use one of {list(SEGMENT_TYPES)}")


def parse_layout(text: str) -> Tuple[str, ...]:
    """'finocyl-bates' -> ('Finocyl', 'BATES'). Case-insensitive."""
    names = {t.lower(): t for t in SEGMENT_TYPES}
    parts = [p.strip().lower() for p in text.replace(',', '-').split('-') if p.strip()]
    if not parts:
        raise ValueError('empty stack layout')
    bad = [p for p in parts if p not in names]
    if bad:
        raise ValueError(f"unknown segment type(s) {bad} in {text!r}; use {list(SEGMENT_TYPES)}")
    layout = tuple(names[p] for p in parts)
    if not valid_layout(layout):
        raise ValueError(f"{text!r}: an EndBurner can only be the head-end (first) segment")
    return layout


def valid_layout(layout) -> bool:
    """An EndBurner segment can only be the head-end segment."""
    return 'EndBurner' not in layout[1:]


def default_layouts(n_segments=(1, 2, 3), mixed_only: bool = False) -> List[Tuple[str, ...]]:
    """Every valid ordered layout with each segment count in n_segments (an
    int or a sequence). A one-segment layout is only the lone EndBurner (the
    other types have their own single-grain sweeps). Same-type stacks such as
    BATES-BATES-BATES are included unless mixed_only: a multi-segment stack
    of one type is how most long real motors are built, and it burns
    differently from one long grain (every segment has its own ends)."""
    counts = [n_segments] if isinstance(n_segments, int) else list(n_segments)
    out = []
    for n in counts:
        for l in itertools.product(SEGMENT_TYPES, repeat=n):
            if not valid_layout(l) or (n == 1 and l != ('EndBurner',)):
                continue
            if mixed_only and len(set(l)) < 2:
                continue
            out.append(l)
    return out


@dataclass(frozen=True)
class StackSpace:
    """Same interface match_curve.py uses for single grains (bounds,
    integer_dims, decode, encode, simulate), for one layout."""
    layout: Tuple[str, ...]
    envelope: StackEnvelope = field(default=DEFAULT_ENVELOPE)

    def __post_init__(self):
        if not valid_layout(self.layout):
            raise ValueError(f"{'-'.join(self.layout)}: an EndBurner can only be the head-end "
                             f"(first) segment")

    @property
    def name(self) -> str:
        # A lone end burner is a grain type of its own, not a stack.
        if self.layout == ('EndBurner',):
            return 'EndBurner'
        return STACK_PREFIX + '-'.join(self.layout)

    def _dims(self):
        env = self.envelope
        throat = env.throat_frac
        if 'EndBurner' in self.layout:
            throat = (min(throat[0], env.end_burner_throat_min), throat[1])
        dims = [('diameter', env.diameter), ('throat_frac', throat),
                ('exit_ratio', env.exit_ratio)]
        for i, t in enumerate(self.layout):
            dims += [(f'{i}.{n}', b) for n, b in segment_dims(t, env)]
        return dims

    @property
    def bounds(self) -> List[Tuple[float, float]]:
        return [b for _, b in self._dims()]

    @property
    def integer_dims(self) -> Tuple[int, ...]:
        return tuple(i for i, (n, _) in enumerate(self._dims())
                     if n.endswith(('numFins', 'numPoints', 'inhibitedEnds')))

    def decode(self, x) -> dict:
        x = list(x)
        diameter, throat_frac, exit_ratio = x[:3]
        throat = diameter * throat_frac
        k = 3
        segments = []
        for t in self.layout:
            n = len(segment_dims(t, self.envelope))
            v = x[k:k + n]
            k += n
            length = v[0] * diameter
            if t == 'EndBurner':
                segments.append({'type': t, 'length': length})
                continue
            inhibited = int(math.floor(v[-1]))
            v = v[:-1]
            if t == 'BATES':
                _, core_frac = v
                segments.append({'type': t, 'length': length,
                                 'coreDiameter': diameter * core_frac})
            elif t == 'Finocyl':
                _, core_frac, num_fins, fl, fw = v
                num_fins = int(math.floor(num_fins))
                core = diameter * core_frac
                segments.append({'type': t, 'length': length, 'coreDiameter': core,
                                 'numFins': num_fins,
                                 'finWidth': math.pi * core / num_fins * fw,
                                 'finLength': (diameter - core) / 2 * fl})
            else:
                _, num_points, pl, pw = v
                point_length = diameter / 2 * pl
                segments.append({'type': t, 'length': length,
                                 'numPoints': int(math.floor(num_points)),
                                 'pointLength': point_length,
                                 'pointWidth': point_length * pw})
            segments[-1]['inhibitedEnds'] = inhibited
        total = sum(s['length'] for s in segments)
        if total > self.envelope.max_total_l_d * diameter:
            scale = self.envelope.max_total_l_d * diameter / total
            for s in segments:
                s['length'] *= scale
        return {'diameter': diameter, 'throat': throat, 'exit': throat * exit_ratio,
                'segments': segments}

    def encode(self, p: dict) -> list:
        """Inverse of decode() (integers at the middle of their interval)."""
        d = p['diameter']
        x = [d, p['throat'] / d, p['exit'] / p['throat']]
        for s in p['segments']:
            if s['type'] == 'EndBurner':
                x.append(s['length'] / d)
                continue
            if s['type'] == 'BATES':
                x += [s['length'] / d, s['coreDiameter'] / d]
            elif s['type'] == 'Finocyl':
                core, n = s['coreDiameter'], s['numFins']
                x += [s['length'] / d, core / d, n + 0.5, s['finLength'] / ((d - core) / 2),
                      s['finWidth'] / (math.pi * core / n)]
            else:
                pl = s['pointLength']
                x += [s['length'] / d, s['numPoints'] + 0.5, pl / (d / 2), s['pointWidth'] / pl]
            x.append(s.get('inhibitedEnds', 0) + 0.5)
        return x

    def simulate(self, params: dict) -> dict:
        return run_stack_sim(params)

    def sample(self, n: int, seed: int = 0) -> List[dict]:
        """n Latin hypercube designs of this layout."""
        from scipy.stats import qmc
        lo, hi = np.array(self.bounds).T
        unit = qmc.LatinHypercube(d=len(lo), seed=seed).random(n)
        return [self.decode(lo + u * (hi - lo)) for u in unit]


def fmt_stack(p: dict) -> str:
    def seg(s):
        body = ', '.join(f"{k}={v}" if isinstance(v, int) else f"{k}={v * 1000:.1f}mm"
                         for k, v in s.items() if k != 'type')
        return f"{s['type']}({body})"
    return (f"OD={p['diameter'] * 1000:.1f}mm throat={p['throat'] * 1000:.2f}mm "
            f"exit={p['exit'] * 1000:.2f}mm | " + ' + '.join(seg(s) for s in p['segments']))


def add_envelope_args(parser: argparse.ArgumentParser):
    """Stack shape limits. The diameter range comes from
    motor_class.add_class_args() (--diameter-mm), shared with single grains."""
    e = DEFAULT_ENVELOPE
    g = parser.add_argument_group('stack envelope (lengths relative to grain diameter)')
    g.add_argument('--stack-segment-l-d', nargs=2, type=float, metavar=('MIN', 'MAX'),
                   default=list(e.segment_l_d), help='segment length / diameter')
    g.add_argument('--stack-max-l-d', type=float, default=e.max_total_l_d,
                   help='total propellant length / diameter cap')
    g.add_argument('--stack-throat-frac', nargs=2, type=float, metavar=('MIN', 'MAX'),
                   default=list(e.throat_frac), help='throat / grain diameter')
    g.add_argument('--stack-exit-ratio', nargs=2, type=float, metavar=('MIN', 'MAX'),
                   default=list(e.exit_ratio), help='exit / throat diameter')


def envelope_from_args(args, diameter_window) -> StackEnvelope:
    return StackEnvelope(diameter=tuple(diameter_window),
                         segment_l_d=tuple(args.stack_segment_l_d),
                         max_total_l_d=args.stack_max_l_d,
                         throat_frac=tuple(args.stack_throat_frac),
                         exit_ratio=tuple(args.stack_exit_ratio))
