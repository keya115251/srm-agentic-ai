"""
Search space for mixed grain stacks (simulator_bridge/stack_motor.py): one
motor made of grain segments of different types stacked in one case, e.g.
'Finocyl-BATES' or 'Star-BATES-Finocyl' (head end first).

A layout (the ordered list of segment types) is fixed for a search; the
optimizer vector holds the shared dimensions and then each segment's own:

    shared:   diameter, throat, exit/throat ratio
    BATES:    length, core fraction of diameter
    Finocyl:  length, core fraction, numFins, fin length and width fractions
    Star:     length, numPoints, point length and width fractions

The fractions and their bounds are the single-grain generators' own
(scripts/generate_sweep_data_*.py), so a segment covers the same geometry
its single-grain counterpart does. The motor envelope (diameter, segment
length, total length, throat, exit ratio) is a StackEnvelope, set from the
command line with add_envelope_args(), so a smaller motor (e.g. 38 mm) is a
flag change rather than a code change. If the segments sum past the
envelope's max_total_length, they are all scaled down by the same factor.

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
from simulator_bridge.stack_motor import SEGMENT_TYPES, run_stack_sim

STACK_PREFIX = 'Stack '


@dataclass(frozen=True)
class StackEnvelope:
    """Motor envelope for stacks. Defaults span the single-grain sweeps:
    60-100 mm OD (the BATES/Finocyl/Star sweeps), throats from the smallest
    single-grain throat to the largest hybrid throat, exit ratios over both,
    and at most 280 mm of propellant (the hybrid sweep's longest motor)."""
    diameter: Tuple[float, float] = (0.06, 0.10)
    segment_length: Tuple[float, float] = (0.04, 0.18)
    max_total_length: float = 0.28
    throat: Tuple[float, float] = (0.010, 0.022)
    exit_ratio: Tuple[float, float] = (1.2, 3.5)


DEFAULT_ENVELOPE = StackEnvelope()


def _int_bounds(b):
    return (b[0], b[1] + 1 - 1e-9)


def segment_dims(seg_type: str, env: StackEnvelope) -> List[Tuple[str, Tuple[float, float]]]:
    if seg_type == 'BATES':
        return [('length', env.segment_length),
                ('core_frac', bates_gen.CORE_DIAMETER_FRAC_BOUNDS)]
    if seg_type == 'Finocyl':
        return [('length', env.segment_length),
                ('core_frac', finocyl_gen.CORE_DIAMETER_FRAC_BOUNDS),
                ('numFins', _int_bounds(finocyl_gen.NUM_FINS_BOUNDS)),
                ('fin_l_frac', finocyl_gen.FIN_LENGTH_FRAC_BOUNDS),
                ('fin_w_frac', finocyl_gen.FIN_WIDTH_FRAC_BOUNDS)]
    if seg_type == 'Star':
        return [('length', env.segment_length),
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
    return tuple(names[p] for p in parts)


def default_layouts(n_segments: int = 2) -> List[Tuple[str, ...]]:
    """Every ordered layout of n_segments that mixes at least two types."""
    return [l for l in itertools.product(SEGMENT_TYPES, repeat=n_segments)
            if len(set(l)) > 1]


@dataclass(frozen=True)
class StackSpace:
    """Same interface match_curve.py uses for single grains (bounds,
    integer_dims, decode, encode, simulate), for one layout."""
    layout: Tuple[str, ...]
    envelope: StackEnvelope = field(default=DEFAULT_ENVELOPE)

    @property
    def name(self) -> str:
        return STACK_PREFIX + '-'.join(self.layout)

    def _dims(self):
        env = self.envelope
        dims = [('diameter', env.diameter), ('throat', env.throat),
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
                     if n.endswith(('numFins', 'numPoints')))

    def decode(self, x) -> dict:
        x = list(x)
        diameter, throat, exit_ratio = x[:3]
        k = 3
        segments = []
        for t in self.layout:
            n = len(segment_dims(t, self.envelope))
            v = x[k:k + n]
            k += n
            if t == 'BATES':
                length, core_frac = v
                segments.append({'type': t, 'length': length,
                                 'coreDiameter': diameter * core_frac})
            elif t == 'Finocyl':
                length, core_frac, num_fins, fl, fw = v
                num_fins = int(math.floor(num_fins))
                core = diameter * core_frac
                segments.append({'type': t, 'length': length, 'coreDiameter': core,
                                 'numFins': num_fins,
                                 'finWidth': math.pi * core / num_fins * fw,
                                 'finLength': (diameter - core) / 2 * fl})
            else:
                length, num_points, pl, pw = v
                point_length = diameter / 2 * pl
                segments.append({'type': t, 'length': length,
                                 'numPoints': int(math.floor(num_points)),
                                 'pointLength': point_length,
                                 'pointWidth': point_length * pw})
        total = sum(s['length'] for s in segments)
        if total > self.envelope.max_total_length:
            scale = self.envelope.max_total_length / total
            for s in segments:
                s['length'] *= scale
        return {'diameter': diameter, 'throat': throat, 'exit': throat * exit_ratio,
                'segments': segments}

    def encode(self, p: dict) -> list:
        """Inverse of decode() (integers at the middle of their interval)."""
        d = p['diameter']
        x = [d, p['throat'], p['exit'] / p['throat']]
        for s in p['segments']:
            if s['type'] == 'BATES':
                x += [s['length'], s['coreDiameter'] / d]
            elif s['type'] == 'Finocyl':
                core, n = s['coreDiameter'], s['numFins']
                x += [s['length'], core / d, n + 0.5, s['finLength'] / ((d - core) / 2),
                      s['finWidth'] / (math.pi * core / n)]
            else:
                pl = s['pointLength']
                x += [s['length'], s['numPoints'] + 0.5, pl / (d / 2), s['pointWidth'] / pl]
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
    e = DEFAULT_ENVELOPE
    g = parser.add_argument_group('stack motor envelope (mm)')
    g.add_argument('--stack-diameter-mm', nargs=2, type=float, metavar=('MIN', 'MAX'),
                   default=[v * 1000 for v in e.diameter])
    g.add_argument('--stack-segment-length-mm', nargs=2, type=float, metavar=('MIN', 'MAX'),
                   default=[v * 1000 for v in e.segment_length])
    g.add_argument('--stack-max-length-mm', type=float, default=e.max_total_length * 1000,
                   help='total propellant length cap')
    g.add_argument('--stack-throat-mm', nargs=2, type=float, metavar=('MIN', 'MAX'),
                   default=[v * 1000 for v in e.throat])
    g.add_argument('--stack-exit-ratio', nargs=2, type=float, metavar=('MIN', 'MAX'),
                   default=list(e.exit_ratio), help='exit / throat diameter')


def envelope_from_args(args) -> StackEnvelope:
    mm = lambda v: tuple(x / 1000 for x in v)
    return StackEnvelope(diameter=mm(args.stack_diameter_mm),
                         segment_length=mm(args.stack_segment_length_mm),
                         max_total_length=args.stack_max_length_mm / 1000,
                         throat=mm(args.stack_throat_mm),
                         exit_ratio=tuple(args.stack_exit_ratio))
