"""Draw the two all-stage framework controls from the verified S5 aggregates."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def draw(data, out):
    ink, gray, blue, teal, amber = '#1c2b39', '#495d6d', '#26577d', '#1d685a', '#b77644'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.6, 'pdf.fonttype': 42,
                         'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': gray, 'ytick.color': gray})
    fig = plt.figure(figsize=(7.2, 2.45))
    fig.text(.016, .945, 'a   Same calls, different scoring rules', weight='bold', fontsize=10)
    fig.text(.016, .864, 'MGH verification · 192 PSGs · nominal receipt', color=gray)
    fig.text(.565, .945, 'b   Same stream, different cadence', weight='bold', fontsize=10)
    fig.text(.565, .864, 'Timed MGH subset · 24 PSGs · measured receipt', color=gray)
    a = fig.add_axes((.203, .226, .308, .52))
    b = fig.add_axes((.616, .226, .350, .52))
    for ax in (a, b):
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#d2dde4')
        ax.grid(axis='x', color='#d2dde4', lw=.55)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
        ax.xaxis.set_major_locator(MultipleLocator(10))
    labels = ['Symmetric ±60 s', 'Post-entry + deadline', 'Also before exit']
    for y, row, color in zip((2, 1, 0), data['fixed_grid_nominal']['cohorts']['MGH verification']['recall_pct'], (gray, blue, teal)):
        m, lo, hi = row
        a.errorbar(m, y, xerr=[[m-lo], [hi-m]], fmt='o', color=color, ms=4, capsize=2, lw=1.1)
        a.text(hi + 1.15, y, f'{m:.1f}', va='center', color=color, fontsize=8.1)
    a.set(xlim=(0, 51), ylim=(-.55, 2.55), xlabel='Ordered recall (%)', yticks=[2, 1, 0], yticklabels=labels)
    timed = data['timed_ungated']
    for y, row in zip((1, 0), timed['measured_levels_30_15']):
        total, unmatched = row['predicted_per_hour'][0], row['unmatched_per_hour'][0]
        matched = total - unmatched
        b.barh(y, matched, height=.42, color=teal)
        b.barh(y, unmatched, left=matched, height=.42, color=amber)
        b.text(total + .85, y, f'{total:.1f}', va='center', color=ink, fontsize=8.1)
    b.set(xlim=(0, 39), ylim=(-.55, 1.55), xlabel='Alerts per scored edge-hour', yticks=[1, 0], yticklabels=['30 s', '15 s'])
    fig.text(.619, .779, '■ Confirmed', color=teal, fontsize=8.2)
    fig.text(.770, .779, '■ Unmatched', color=amber, fontsize=8.2)
    # All marks are editable vectors; strip wall-clock metadata for deterministic reproduction.
    fig.savefig(out, metadata={'Title': 'Ordered transition framework checks', 'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    draw(json.loads(a.data.read_bytes()), a.out)


if __name__ == '__main__':
    main()
