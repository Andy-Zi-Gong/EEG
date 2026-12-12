"""Architecture and stage profiles for the matched single-epoch EEG study.

The diagram encodes the training protocol and no observed waveforms. Profile
panels use only the aggregate row-normalized counts and ranking estimates that
build_exhibits.py verifies against the pinned archives.
"""
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

STAGES = ('W', 'N1', 'N2', 'N3', 'REM')
ARMS = ('A', 'A_B', 'A_P', 'A_P_B')
LABELS = (r'$A$', r'$A+B$', r'$A+P$', r'$A+P+B$')
GRIDS = (('oa_scorer1_common', 'OA1'), ('hmc', 'HMC'))
INK, MUTED, EDGE, LIGHT = '#182b40', '#405268', '#ccd7e2', '#f4f7fa'
BLUE, TEAL, ORANGE, PURPLE = '#2b6095', '#177967', '#a6501b', '#655290'
LATENT, BAND, CHANGE = '#e8f0fa', '#e6f3ef', '#fcf0e5'


def architecture():
    fig, ax = plt.subplots(figsize=(6.8, 5.85))
    fig.subplots_adjust(left=.012, right=.988, bottom=.012, top=.988)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis('off')

    def txt(x, y, s, size=8.4, color=INK, weight='normal', ha='left', **kwargs):
        return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
                       ha=ha, va='center', zorder=5, **kwargs)

    def box(x, y, w, h, fc='white', ec=EDGE, lw=.78, ls='-', pad=.19):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad={pad},rounding_size=.9',
                                    edgecolor=ec, facecolor=fc, linewidth=lw, linestyle=ls, zorder=1))

    def title(mark, x, y, s):
        box(x, y-1.45, 3.55, 2.9, INK, INK, lw=0)
        txt(x+1.78, y, mark, 8.4, 'white', 'bold', 'center')
        txt(x+5, y, s, 10.1, weight='bold')

    def connect(x1, y1, x2, y2, color=MUTED, dashed=False, scale=8):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', shrinkA=0, shrinkB=0,
                                    mutation_scale=scale, color=color, lw=.86,
                                    linestyle=(0, (3, 2)) if dashed else '-', zorder=4))

    def card(x, y, w, h, heading, detail, fc='white', ec=EDGE, size=8.4):
        box(x, y, w, h, fc, ec)
        txt(x+w/2, y+h*.68, heading, size, weight='bold', ha='center')
        txt(x+w/2, y+h*.29, detail, 7.55, color=MUTED, ha='center', linespacing=1.1)

    title('a', 1.4, 97, 'Shared one-epoch backbone')
    txt(98.0, 97, 'Applied to each epoch separately', 7.5, MUTED, ha='right')
    card(1.5, 81.8, 18, 10.4, 'One EEG epoch', '30 s at 200 Hz\n6,000 samples')
    card(24.4, 81.8, 20.1, 10.4, 'Patch projection', '120 × 50 samples\n+ absolute positions')
    box(49.3, 81.8, 27.2, 10.4, LATENT, '#99b4ce')
    txt(62.9, 90.05, 'Residual Conv1D blocks', 8.25, INK, 'bold', 'center')
    txt(50.6, 86.95, 'Dilation', 6.85, MUTED)
    for i, dilation in enumerate((1, 2, 4, 8)):
        x = 58.7 + 4.23*i
        box(x, 85.55, 2.84, 2.65, 'white', '#99b4ce', lw=.54, pad=.06)
        txt(x+1.42, 86.9, str(dilation), 7.3, BLUE, 'bold', 'center')
        if i < 3:
            connect(x+2.97, 86.9, x+4.15, 86.9, BLUE, scale=4.3)
    txt(62.9, 83.42, 'Kernel 3 · field 31 tokens', 7.45, MUTED, ha='center')
    card(81.1, 81.8, 17.4, 10.4, 'Output tokens', '120 positions\nwidth 192')
    for x1, x2 in ((19.85, 23.9), (44.85, 48.8), (76.85, 80.65)):
        connect(x1, 87, x2, 87)
    for j in range(10):
        x = 1.55 + j*1.57
        hidden = j in (1, 2, 5, 8, 9)
        ax.add_patch(Rectangle((x, 77.0), 1.23, 1.75, facecolor='white' if hidden else BLUE,
                               edgecolor=BLUE, lw=.7, linestyle=(0, (2, 1)) if hidden else '-'))
    txt(18.4, 77.9, 'Online path: 54 of 120 tokens masked during training (pattern schematic)',
        7.65, MUTED)
    ax.plot([1.4, 98.6], [74.4, 74.4], lw=.85, color=EDGE)

    title('b', 1.4, 71.5, 'Training-only prediction paths')
    connect(72.6, 71.5, 67.0, 71.5, color=BLUE, dashed=True)
    txt(74.0, 71.5, 'Supervisory target', 7.6, MUTED)
    for x, s in ((8.9, 'Waveform inputs'), (39.7, 'Predictor on visible features'), (73.0, 'Targets from full epochs')):
        txt(x, 67.1, s, 7.6, MUTED, 'bold')
    rows = [
        ('A', BLUE, LATENT, 56.8, 'Triplet + endpoints', '3 + 2 waveform passes',
         'Masked latent head', 'Two attention blocks', 'EMA teacher', 'Full epochs → hidden latents'),
        ('P', TEAL, BAND, 46.55, 'Triplet path', 'Same three epochs',
         'Patch-power head', 'Masked queries × five bands', 'Patch log band power', 'Five bands, 0.5–30 Hz'),
        ('B', ORANGE, CHANGE, 36.3, 'Ordered endpoints', '',
         'Slow-change head', 'Pooled visible endpoints', 'Signed slow changes', 'Two sides · 30, 60, 90 s'),
    ]
    for tag, color, fill, y, a, aa, b, bb, c, cc in rows:
        box(1.5, y+.55, 5.4, 7.6, color, color, lw=0)
        txt(4.2, y+4.35, f'${tag}$', 11.5, 'white', 'bold', 'center')
        card(8.9, y, 24.2, 8.7, a, aa, size=8.35)
        card(39, y, 28.1, 8.7, b, bb, fill, ec=color)
        card(73, y, 25.5, 8.7, c, cc, size=8.22)
        connect(33.45, y+4.3, 38.55, y+4.3, color=color)
        connect(72.55, y+4.3, 67.55, y+4.3, color=color, dashed=True)
    for j in range(5):
        active = j in (0, 4)
        ax.add_patch(Rectangle((15.6+2.28*j, 37.55), 1.7, 1.7, facecolor=ORANGE if active else 'white',
                               edgecolor=ORANGE, lw=.65, linestyle='-' if active else (0, (2, 1)), zorder=3))
    txt(8.9, 33.35, 'For $B$, the three interior epochs enter target construction only.', 7.5, MUTED)
    ax.plot([1.4, 98.6], [30.8, 30.8], lw=.85, color=EDGE)

    title('c', 1.4, 27.45, 'Matched factorial')
    title('d', 53.1, 27.45, 'Single-epoch inference')
    ax.plot([50.4, 50.4], [1.0, 29.25], lw=.75, color=EDGE)
    txt(21.05, 22.5, 'No $P$', 7.75, MUTED, ha='center')
    txt(39.55, 22.5, 'With $P$', 7.75, MUTED, ha='center')
    for y, r in ((14.5, 'No $B$'), (6.75, 'With $B$')):
        txt(1.45, y+2.75, r, 7.75, MUTED)
    for x, y, label, fc in ((13.3,14.5,r'$A$',LIGHT), (31.8,14.5,r'$A+P$',BAND),
                             (13.3,6.75,r'$A+B$',CHANGE), (31.8,6.75,r'$A+P+B$','#f2eee5')):
        box(x, y, 15.5, 5.5, fc)
        txt(x+7.75, y+2.75, label, 9.5, ha='center')
    txt(1.45, 2.95, 'Same waveform exposure · 4,000 updates per fit', 7.35, MUTED)

    card(53.3, 12.15, 12.65, 9.9, 'Current EEG', '30 s, no mask', size=7.85)
    card(69.45, 12.15, 13.0, 9.9, 'Frozen CNN', 'Token mean', LATENT, '#99b4ce', size=7.85)
    card(85.95, 12.15, 12.55, 9.9, 'FIT16 ridge', 'Five scores', size=7.85)
    for x1, x2 in ((66.3,69.05), (82.8,85.55)):
        connect(x1, 17.1, x2, 17.1, scale=7.5)
    txt(53.4, 8.4, 'Unmasked scoring; largest score selects the stage', 7.45, MUTED)
    txt(53.4, 3.75, 'No neighbouring epoch or target adaptation', 7.45, MUTED)
    return fig


def _read(profiles):
    if tuple(profiles['stages']) != STAGES or tuple(profiles['arms']) != ARMS or profiles['n_schedules'] != 3:
        raise ValueError('unexpected stage/arm/schedule metadata')
    for key, title in GRIDS:
        g = profiles['grids'][key]
        rates = np.asarray(g['row_percent'], dtype=float)
        auc = np.asarray(g['rem_n2_auc_percent'], dtype=float)
        n = np.asarray(g['row_units'])
        if (rates.shape != (4, 5, 5) or auc.shape != (4,) or n.shape != (5,)
                or not ((rates >= 0) & (rates <= 100)).all() or not ((auc >= 0) & (auc <= 100)).all()
                or not ((n > 0) & (n <= g['units'])).all() or not (0 < g['auc_units'] <= min(n[2], n[4]))):
            raise ValueError('unexpected stage profile values: ' + key)
        np.testing.assert_allclose(rates.sum(-1), 100, rtol=0, atol=1e-10)
        yield title, rates, auc


def _matrix(ax, values, palette, norm, *, bottom=True, left=True, signed=False, mark=False, small=False):
    # Vector cells (pcolormesh) rather than a resampled raster (imshow).
    edges = np.arange(6) - .5
    m = ax.pcolormesh(edges, edges, values, cmap=palette, norm=norm,
                      edgecolors='#ffffff', linewidth=.44, antialiased=True, rasterized=False)
    ax.set(xlim=(-.5, 4.5), ylim=(4.5, -.5), aspect='equal', xticks=range(5), yticks=range(5),
           xticklabels=STAGES if bottom else [], yticklabels=STAGES if left else [])
    ax.tick_params(length=0, pad=3, labelsize=7.05 if small else 7.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, j in np.ndindex(values.shape):
        v = values[i,j]
        r, g, b, _ = m.cmap(norm(v))
        linear = [(x / 12.92 if x <= .04045 else ((x+.055)/1.055)**2.4) for x in (r,g,b)]
        lum = np.dot(linear, [.2126,.7152,.0722])
        label = (f'{v:.0f}' if small else '0.0' if abs(v) < .05
                 else f'{v:+.1f}'.replace('-', '−') if signed else f'{v:.1f}')
        ax.text(j, i, label, ha='center', va='center', fontsize=7.5 if small else 8.25,
                fontweight='bold' if i == j else 'normal', color='white' if lum < .176 else '#152335')
    if mark:
        # Enclose the two pre-existing REM diagnostic cells without implying a p-value.
        for i, j in ((4, 2), (4, 4)):
            for lw, ec in ((1.55, 'white'), (.65, INK)):
                ax.add_patch(Rectangle((j-.477, i-.477), .954, .954, fill=False, lw=lw, ec=ec, zorder=5))
    return m


def _bar(fig, image, rect, ticks, label=None, orient='vertical'):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(image, cax=cax, ticks=ticks, orientation=orient)
    cb.outline.set_linewidth(.6)
    cb.ax.tick_params(length=2.1, labelsize=7.25, pad=2)
    if label is not None:
        cb.set_label(label, fontsize=7.85)
    return cb


def confusion_interaction(profiles):
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.38))
    fig.subplots_adjust(left=.105, bottom=.108, top=.873, right=.874, hspace=.28, wspace=.41)
    absolute = Normalize(0, 100)
    delta = TwoSlopeNorm(vmin=-30, vcenter=0, vmax=30)
    for i, (g, x, _) in enumerate(_read(profiles)):
        shift = (x[3]-x[2])-(x[1]-x[0])
        np.testing.assert_allclose(shift.sum(-1), 0, rtol=0, atol=1e-10)
        if np.abs(shift).max() > 30:
            raise ValueError('signed color scale would clip an interaction')
        l, r = axes[i]
        a = _matrix(l, x[3], 'cividis', absolute, mark=True)
        d = _matrix(r, shift, 'PuOr_r', delta, signed=True, mark=True)
        for j, side in enumerate((l, r)):
            side.set_title(f'{chr(97+2*i+j)}  {g}', loc='left', fontweight='bold', fontsize=9.3, pad=5)
    ll, rr = axes[0]
    for ax, title in ((ll, 'Joint arm: $A+P+B$'), (rr, 'Interaction: cell-level difference')):
        p = ax.get_position()
        fig.text((p.x0+p.x1)/2, .966, title, ha='center', va='center', fontsize=10.1, weight='bold')
    _bar(fig, a, (.433,.213,.018,.550), (0,25,50,75,100), 'Row-normalized rate (%)')
    _bar(fig, d, (.881,.213,.018,.550), (-30,-15,0,15,30), 'Interaction (pp)')
    fig.text(.018, .491, 'Reference stage', rotation=90, va='center', ha='center', fontsize=8.55)
    fig.text(.496, .034, 'Predicted stage', ha='center', va='center', fontsize=8.55)
    return fig


def all_arm_confusions(profiles):
    fig, axs = plt.subplots(2, 4, figsize=(6.55, 3.85))
    fig.subplots_adjust(left=.128, right=.991, top=.903, bottom=.225, hspace=.247, wspace=.10)
    norm = Normalize(0, 100)
    for i, (g, x, _) in enumerate(_read(profiles)):
        for j, arm in enumerate(LABELS):
            m = _matrix(axs[i,j], x[j], 'cividis', norm, left=j==0, small=True)
            if i == 0:
                axs[i,j].set_title(arm, fontsize=9.6, fontweight='bold', pad=7)
        p = axs[i,0].get_position()
        fig.text(.023, (p.y0+p.y1)/2, g, ha='left', va='center', fontsize=9.1, weight='bold')
    fig.text(.559, .139, 'Predicted stage', ha='center', va='center', fontsize=8.35)
    cb = _bar(fig, m, (.30,.085,.52,.02), (0,25,50,75,100), orient='horizontal')
    cb.set_label('Row-normalized rate (%)', fontsize=7.75, labelpad=2.6)
    return fig


def stage_radar(profiles):
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.37))
    fig.subplots_adjust(left=.013, right=.987, top=.89, bottom=.165, wspace=.05)
    theta = np.pi / 2 - np.arange(6)*np.pi/3
    rays = np.c_[np.cos(theta), np.sin(theta)]
    labels = (*STAGES, 'REM–N2\nAUC')
    styles = ((MUTED, ':', 'o'), (ORANGE, '--', '^'), (TEAL, '-.', 's'), (BLUE, '-', 'D'))
    for i, ((g, x, auc), ax) in enumerate(zip(_read(profiles), axs)):
        ax.set(xlim=(-1.31, 1.31), ylim=(-1.16, 1.19), aspect='equal')
        ax.axis('off')
        for v in (.25, .50, .75, 1):
            ax.add_patch(Polygon(v*rays, closed=True, fill=False, ec=EDGE, lw=.85 if v==1 else .64))
        for vec in rays:
            ax.plot([0,vec[0]], [0,vec[1]], color=EDGE, lw=.61, zorder=0)
        for j, (a, b) in enumerate(1.12*rays):
            ax.text(a, b, labels[j], ha='center', va='center', fontsize=8.2, color=INK, linespacing=1.04)
        for v in (0, .25, .50, .75, 1):
            ax.text(.052, v-.022, f'{int(v*100)}', fontsize=7.25, ha='left', color=MUTED,
                    bbox={'fc':'white','ec':'none','alpha':.90,'pad':.35}, zorder=6)
        values = np.c_[x.diagonal(axis1=1, axis2=2), auc]
        for y, (color, line, marker) in zip(values, styles):
            path = rays*y[:,None]/100
            loop = np.vstack((path, path[0]))
            ax.plot(loop[:,0], loop[:,1], color=color, linewidth=1.45, ls=line, zorder=3)
            ax.plot(path[:,0], path[:,1], color=color, marker=marker, ms=3.75,
                    ls='none', markerfacecolor='white', mew=1.0, zorder=4)
        ax.set_title(f'{chr(97+i)}  {g}', loc='left', fontweight='bold', fontsize=9.55, pad=3)
    handles = [Line2D([0],[0], color=c, ls=s, marker=m, markersize=4, markerfacecolor='white',
                      lw=1.4, label=a) for a, (c,s,m) in zip(LABELS,styles)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,.056), ncol=4,
               fontsize=8.4, frameon=False, handlelength=2.3, columnspacing=1.8)
    fig.text(.5, .027, 'Five stage recalls and one pairwise AUC, all on the 0–100% scale',
             ha='center', va='center', fontsize=7.55, color=MUTED)
    return fig
