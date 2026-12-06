"""Plot local and full-range timing sensitivities from participant-free aggregates."""
from argparse import ArgumentParser
import json
from pathlib import Path

from render_n2 import BLUE, GRID, ORANGE, SLATE, init, save, style_grid
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


PANELS = (
    ('a', 'Receipt timestamp bias', 'receipt_shift', None, -30, 30, 1, 'Bias (ms)'),
    ('b', 'Joint N2 boundary shift near zero', 'reference_shift', 'both', -30, 30, 1, 'Shift (ms)'),
    ('c', 'Additional receipt latency', 'receipt_shift', None, 0, 30_000, 1000, 'Added latency (s)'),
    ('d', 'Joint N2 boundary shift across scales', 'reference_shift', 'both', -15_000, 15_000, 1000, 'Shift (s)'),
)
GROUPS = (('mgh', 'MGH timed verification', BLUE, 'o', '-'), ('isruc', 'ISRUC-I R1 transfer', ORANGE, '^', '--'))


def render(data, out):
    init()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.12), sharey=True)
    fig.subplots_adjust(left=.122, right=.976, bottom=.113, top=.858, wspace=.16, hspace=.53)
    for ax, (panel, title, mode, variant, low, high, unit, xlabel) in zip(axes.flat, PANELS):
        if panel == 'a':
            ax.axvspan(-30, 0, color='#f0f4f7', zorder=0)
        ax.axhline(0, color=SLATE, ls=':', lw=.8)
        ax.axvline(0, color=GRID, ls='--', lw=.65)
        for group, _, color, marker, ls in GROUPS:
            cells = data['cohorts'][group]['deadlines']['60000'][mode]
            if variant:
                cells = cells[variant]
            offsets = sorted(k for k in map(int, cells) if low <= k <= high)
            xs = [k / unit for k in offsets]
            means = [cells[str(k)]['contrast_pp']['mean'] for k in offsets]
            ax.plot(xs, means, color=color, ls=ls, lw=1.15, marker=marker, ms=2.7, alpha=.9)
        width = (high-low)/unit
        ax.set(xlim=(low/unit-width*.03, high/unit+width*.03), ylim=(-15, 10), xlabel=xlabel)
        ax.set_yticks((-15, -10, -5, 0, 5, 10))
        ax.set_xticks({
            'a': (-30, -20, -10, 0, 10, 20, 30), 'b': (-30, -20, -10, 0, 10, 20, 30),
            'c': (0, 5, 10, 15, 20, 25, 30), 'd': (-15, -10, -5, 0, 5, 10, 15),
        }[panel])
        ax.set_title(f'{panel}   {title}', loc='left', fontsize=8.8, fontweight='bold', pad=6)
        style_grid(ax)
    fig.legend(handles=[Line2D([0], [0], color=c, ls=s, marker=m, ms=4, label=name)
                        for _, name, c, m, s in GROUPS], loc='upper center', bbox_to_anchor=(.55, .997),
               ncol=2, frameon=False, fontsize=8.8)
    fig.text(.026, .493, '15 s minus 30 s confirmed recall (percentage points)', fontsize=9,
             rotation=90, va='center')
    fig.text(.124, .021, 'Exact 60.000 s. Shaded region in (a) allows apparent receipts before cutoff.', fontsize=7.7, color=SLATE)
    save(fig, out, 'N2 recall contrast under clock and reference offsets')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    render(json.loads(a.data.read_bytes()), a.out)


if __name__ == '__main__':
    main()
