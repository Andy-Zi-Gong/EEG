"""Draw vector recall/workload curves from S10's full fixed-gate sweep, no clinical inputs."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

INK, SLATE, GRID, BLUE, ORANGE = '#1c2b39', '#495d6d', '#d2dde4', '#26577d', '#9c4a26'
ARMS = ((30, 75, BLUE, 'o'), (15, 165, ORANGE, '^'))
COHORTS = (('mgh', 'MGH verification', '24 timed PSGs'), ('isruc', 'ISRUC-I R1 transfer', '97 clinical PSGs'),
           ('hsl', 'Tsukuba HSL', '30 nights, affine sensitivity'))


def render(input_csv, target):
    with input_csv.open(encoding='utf-8', newline='') as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == 3 * 2 * 2 * 81
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'pdf.fonttype': 42,
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': GRID,
                         'xtick.color': SLATE, 'ytick.color': SLATE, 'pdf.compression': 9})
    fig, grid = plt.subplots(2, 3, figsize=(7.10, 4.35), sharex=True, sharey=True)
    plt.subplots_adjust(top=.795, bottom=.131, left=.115, right=.985, hspace=.34, wspace=.14)
    for i, d in enumerate((60024, 60000)):
        for j, (cohort, title, size) in enumerate(COHORTS):
            ax = grid[i, j]
            for hop, marker_gate, color, shape in ARMS:
                rows = sorted((u for u in raw if u['cohort'] == cohort and int(u['deadline_ms']) == d
                               and int(u['cadence_s']) == hop), key=lambda u: int(u['gate_s']), reverse=True)
                assert [int(r['gate_s']) for r in rows] == list(range(1200, -1, -15))
                x = [float(r['achieved_mean_per_h']) for r in rows]
                y = [float(r['recall_pct']) for r in rows]
                assert all(a <= b for a, b in zip(x, x[1:]))
                use = (1200 - marker_gate) // 15
                ax.plot(x, y, color=color, alpha=.72, lw=.9, marker=shape, ms=1.6,
                        ls='-' if hop == 30 else '--')
                ax.plot(x[use], y[use], marker=shape, color=color, mec='white', mew=.62, ms=6.6, zorder=3)
            if i == 0:
                ax.text(.5, 1.18, title, transform=ax.transAxes, ha='center', color=INK, fontsize=9.4, weight='bold')
                ax.text(.5, 1.07, size, transform=ax.transAxes, ha='center', color=SLATE, fontsize=7.6)
            ax.axvline(5, color=SLATE, lw=.65, alpha=.7, dashes=(2, 2), zorder=1)
            ax.set_xlim(0.9, 11.6)
            ax.set_ylim(0, 40)
            ax.xaxis.set_major_locator(MultipleLocator(2))
            ax.yaxis.set_major_locator(MultipleLocator(10))
            ax.grid(axis='y', color=GRID, lw=.55)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(pad=2, length=2.8, labelsize=7.5)
            ax.text(.97, .07, f'{d / 1000:.3f} s', transform=ax.transAxes, ha='right', color=SLATE, fontsize=7.6,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.2, 'alpha': .95})
    fig.legend(handles=[Line2D([0], [0], color=c, marker=m, lw=1.4, ms=4.2, label=f'{h}-s calls',
                               linestyle='-' if h == 30 else '--') for h, _, c, m in ARMS],
               loc='upper center', bbox_to_anchor=(.55, .996), frameon=False, ncol=2, columnspacing=2.0)
    fig.text(.017, .49, 'Confirmed N2 recall (%)', rotation=90, va='center', fontsize=9)
    fig.text(.55, .035, 'Mean alerts per scored edge-hour', ha='center', fontsize=9)
    fig.savefig(target, metadata={'Title': 'Paired N2 recall and workload across the complete gate grid',
                                  'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out / 'Fig06.pdf'
    render(args.input, target)
    info = {p.name: sha256(p.read_bytes()).hexdigest() for p in (args.input, target)}
    (args.out / 'FIG06_PROVENANCE.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
