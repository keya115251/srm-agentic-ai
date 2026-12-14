"""
Print-size figure for the poster: a 2 x 3 grid of benchmark targets with
the matcher's best design, from match_curve.py --save-json results.

Usage:
    python scripts/plot_poster_grid.py --out poster_grid.png \
        outputs/poster/F-AeroTech-F39T.json:data/benchmark/F-AeroTech-F39T.csv:"AeroTech F39T" ...
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from design_agent.match_curve import read_target  # noqa: E402

LABELS = {'Finocyl': 'Finocyl', 'BATES': 'BATES', 'Star': 'Star', 'Hybrid': 'Finocyl + BATES'}


def best(path):
    with open(path) as f:
        entries = [e for e in json.load(f) if 'match' in e and e.get('penalty', 0) == 0]
    return min(entries, key=lambda e: e['match']['match_error'])


def design_name(grain):
    if grain.startswith('Stack '):
        return grain[6:].replace('-', ' + ') + ' stack'
    return LABELS.get(grain, grain) + ' grain'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('panels', nargs=6, help='result.json:target.csv:title')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dpi', type=int, default=300)
    args = ap.parse_args()

    plt.rcParams.update({'font.size': 22, 'axes.titlesize': 26, 'axes.labelsize': 22,
                         'xtick.labelsize': 18, 'ytick.labelsize': 18, 'legend.fontsize': 18,
                         'axes.linewidth': 1.5})
    fig, axes = plt.subplots(2, 3, figsize=(24, 13))
    for ax, panel in zip(axes.flat, args.panels):
        result, target, title = panel.split(':', 2)
        e = best(result)
        t, f = read_target(target)
        ax.plot(t, f, color='black', lw=3.5, label='Target (measured)')
        ax.plot(e['time'], e['thrust'], color='#d95f02', lw=3.5, ls='--',
                label='Best design (simulated)')
        m = e['match']
        ax.set_title(f"{title}", fontweight='bold', pad=12)
        ax.text(0.5, 0.05, f"{design_name(e['grain'])}\nerror {m['match_error']:.3f}\n"
                            f"impulse {100 * m['impulse_error']:+.1f}%",
                transform=ax.transAxes, ha='center', va='bottom', fontsize=19,
                bbox=dict(boxstyle='round,pad=0.4', fc='white', ec='0.6', alpha=0.9))
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Thrust (N)')
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        ax.grid(alpha=0.3, lw=1)
    axes.flat[0].legend(loc='upper right', framealpha=0.9)
    fig.tight_layout(h_pad=2.5, w_pad=2.5)
    fig.savefig(args.out, dpi=args.dpi)
    print(f"Saved {args.out}")


if __name__ == '__main__':
    main()
