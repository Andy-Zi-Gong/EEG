"""Draw the N2 deadline response using aggregate results only."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np
from render_n2 import BLUE, GRID, INK, ORANGE, SLATE, init, plt, save


COHORTS = (('mgh', 'MGH timed verification', '24 PSGs', BLUE),
           ('isruc_r1', 'ISRUC-I R1 frozen transfer', '97 PSGs', '#1d685a'))


def read_curve(path):
    groups = {cohort: [] for cohort, *_ in COHORTS}
    with Path(path).open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            if row['cohort'] in groups:
                groups[row['cohort']].append([int(row['deadline_ms']),
                                             *(float(row[k]) for k in ('low_pp', 'delta_pp', 'high_pp'))])
    for key, records in groups.items():
        data = np.asarray(records)
        assert len(data) > 70 and data[0, 0] == 1 and data[-1, 0] == 120000
        assert np.all(np.diff(data[:, 0]) > 0) and np.all(data[:, 1] <= data[:, 3])
        groups[key] = data
    return groups


def draw(path, out):
    init()
    curves = read_curve(path)
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.85), sharey='row')
    fig.subplots_adjust(left=.125, right=.984, top=.851, bottom=.137, hspace=.79, wspace=.16)
    for col, (key, title, roster, color) in enumerate(COHORTS):
        d, lo, mid, hi = curves[key].T
        top, zoom = axes[:, col]
        top.set_title(title, loc='left', fontweight='bold', fontsize=9.5, pad=19)
        top.text(0, 1.055, roster, transform=top.transAxes, color=SLATE, fontsize=8)
        for a, t in ((top, d/1000), (zoom, d-60000)):
            a.axhline(0, linewidth=.8, color=SLATE, zorder=1)
            a.fill_between(t, lo, hi, step='post', alpha=.16, color=color, linewidth=0, zorder=2)
            a.step(t, mid, where='post', linewidth=1.55, color=color, zorder=3)
            a.yaxis.grid(linewidth=.6, color=GRID, alpha=.72)
            a.tick_params(axis='both', labelsize=8.3, length=3)
            a.spines[['top', 'right']].set_visible(False)
        top.set(xlim=(0, 120), xticks=(0, 30, 60, 90, 120), ylim=(-4.5, 13.5), yticks=(-4, 0, 4, 8, 12),
                xlabel='Receipt deadline (s)')
        top.axvline(60, color=ORANGE, ls=(0, (2, 2)), lw=1.0, alpha=.9)
        zoom.set(xlim=(-10, 60), xticks=(-10, 0, 12, 24, 42, 60), ylim=(-3.3, 6.4), yticks=(-3, 0, 3, 6),
                 xlabel='Receipt deadline relative to 60 s (ms)')
        for anchor in (0, 24):
            zoom.axvline(anchor, color=ORANGE, ls=(0, (2, 2)), lw=1.0, alpha=.9)
            k = int(np.searchsorted(d, 60000+anchor))
            zoom.plot(anchor, mid[k], 'o', ms=4.2, mfc='white', mec=color, mew=1.1, zorder=4)
    fig.text(.087, .92, 'a', fontsize=10.5, color=INK, fontweight='bold')
    fig.text(.087, .435, 'b', fontsize=10.5, color=INK, fontweight='bold')
    fig.text(.029, .48, 'N2 recall difference (percentage points)\n15 s minus 30 s', ha='center', va='center',
             rotation='vertical', fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(fig, out, 'N2 recall difference across receipt deadlines')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    draw(args.data, args.out)


if __name__ == '__main__':
    main()
