"""Regenerate the 7 band-dependent publication figures with studentized simultaneous 95% bands
at 600 dpi (PNG, PDF, SVG), matching the exact Graphite and plum visual style of the original
figures without modifying work/ or writing any new figure manifest.

Reads:  work/manuscript/statistics/original_sensitivity/analysis.json (methods['studentized'])
Writes: Threat_Belief_Mathematics_Figures/{figure_1_primary_regimes, figure_2_effects_beta_2p5,
        supp_effects_beta_0, supp_effects_beta_0p5, supp_effects_beta_1,
        supp_regimes_margin_0p01, supp_regimes_margin_0p05}.{png,pdf,svg}
Leaves figure_3_belief_decomposition and figure_4_fixed_w untouched.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
REPL = HERE.parent
DEFAULT_OUT = REPL.parent / 'Threat_Belief_Mathematics_Figures'
ORIG_ANALYSIS = REPL / 'work' / 'manuscript' / 'statistics' / 'original_sensitivity' / 'analysis.json'

# Load Arial font cleanly (Linux install or Windows fallback)
for font_path in (
    Path('/usr/local/share/fonts/a/arial.ttf'),
    Path('C:/Windows/Fonts/arial.ttf'),
    Path('C:/Windows/Fonts/arialbd.ttf'),
    Path('C:/Windows/Fonts/ariali.ttf'),
    Path('C:/Windows/Fonts/arialbi.ttf'),
):
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8,
    'axes.titlesize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'svg.fonttype': 'none', 'mathtext.fontset': 'stixsans', 'text.color': '#30343B',
    'axes.labelcolor': '#30343B', 'xtick.color': '#30343B', 'ytick.color': '#30343B',
    'hatch.linewidth': .35, 'axes.unicode_minus': True, 'savefig.facecolor': 'white',
})

MU = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
Q = (0.2, 0.5, 0.8)
BETA = (0.0, 0.5, 1.0, 2.5)
MODES = ('direct', 'reweight', 'both')
METRICS = ('share_rate', 'mean_belief')
PLUM = '#674963'
OCHRE = '#A67A31'
GRAPHITE = '#30343B'
GRAY = '#8E9097'
COLORS = dict(direct=PLUM, reweight=OCHRE, both=GRAPHITE)
MARKERS = dict(direct='s', reweight='^', both='D')
LABELS = dict(direct='Direct', reweight='Reweighting', both='Both')
X0 = -0.070


def style_axes(ax):
    ax.set_facecolor('white')
    ax.grid(axis='y', color='#D9D9DF', lw=.4, zorder=0)
    for spine in ax.spines.values():
        spine.set_color('#626269')
        spine.set_linewidth(.55)
    ax.tick_params(width=.5, length=2.5, pad=2.5)


def break_mu_axis(ax, bottom=True):
    ax.axvspan(-.033, -.010, color='white', zorder=1)
    ax.axvline(-.023, color='#D0D0D5', lw=.55, zorder=1)
    ax.set_xlim(-.105, .525)
    ticks = [X0, .02, .15, .30, .50]
    ax.set_xticks(ticks)
    ax.set_xticklabels(['0*', '.02', '.15', '.30', '.50'])
    if bottom:
        kw = dict(transform=ax.get_xaxis_transform(), color='#626269', clip_on=False, lw=.6)
        ax.plot([-.030, -.020], [-.012, .012], **kw)
        ax.plot([-.018, -.008], [-.012, .012], **kw)


def save_fig(fig, out_dir, stem, dpi=600):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg', 'pdf'):
        kwargs = {'dpi': dpi} if ext == 'png' else {}
        fig.savefig(out_dir / f'{stem}.{ext}', **kwargs)
    plt.close(fig)
    print(f'Saved {stem} (png@{dpi}dpi, svg, pdf)', flush=True)


def render_effects(indexed, domains, beta, out_dir, dpi=600):
    fig, axes = plt.subplots(3, 2, figsize=(5.45, 6.30), sharex=True)
    fig.subplots_adjust(left=.12, right=.98, bottom=.105, top=.830, hspace=.40, wspace=.39)
    for ri, q in enumerate(Q):
        for ci, metric in enumerate(METRICS):
            ax = axes[ri, ci]
            style_axes(ax)
            break_mu_axis(ax, bottom=(ri == 2))
            ax.axhline(0, color=GRAY, lw=.65)
            ax.axhline(2, color=GRAY, lw=.7, ls=(0, (1.5, 2)))
            for mode in MODES:
                rr = [indexed[mu, q, beta, mode, metric] for mu in MU]
                y = np.array([r['estimate'] * 100.0 for r in rr])
                lo = np.array([r['lower'] * 100.0 for r in rr])
                hi = np.array([r['upper'] * 100.0 for r in rr])
                ax.fill_between(MU[1:], lo[1:], hi[1:], color=COLORS[mode], alpha=.12, lw=0, zorder=2)
                kw = dict(color=COLORS[mode], marker=MARKERS[mode], markersize=3, lw=1.2,
                          markeredgewidth=.5, markerfacecolor='white' if mode == 'reweight' else COLORS[mode], zorder=3)
                ax.plot(MU[1:], y[1:], ls=(0, (4, 2)) if mode == 'reweight' else '-', **kw)
                ax.errorbar([X0], [y[0]], yerr=[[y[0] - lo[0]], [hi[0] - y[0]]], fmt='none',
                            ecolor=COLORS[mode], elinewidth=.7, capsize=1.4, zorder=2)
                ax.plot([X0], [y[0]], linestyle='none', **kw)
            ax.set_ylim(*domains[metric])
            ax.set_ylabel(r'$\Delta R$ (pp)' if ci == 0 else r'$\Delta B$ (pp)')
            ax.text(.01, 1.035, f'({chr(97 + ri * 2 + ci)})  ' + rf'$q={q:g}$',
                    transform=ax.transAxes, fontsize=8, va='bottom')
            if ri == 0:
                ax.set_title('Amplification' if ci == 0 else 'Mean belief', pad=21)
            if ri == 2:
                ax.set_xlabel(r'Between-community mixing $\mu$')
    handles = [Line2D([0], [0], color=COLORS[m], lw=1.3, ls=(0, (4, 2)) if m == 'reweight' else '-',
                      marker=MARKERS[m], markersize=3.5,
                      markerfacecolor='white' if m == 'reweight' else COLORS[m],
                      label=LABELS[m]) for m in MODES]
    fig.text(.12, .984, rf'Belief reinforcement $\beta_N={beta:g}$ (studentized 95% bands)', fontsize=9, va='top')
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.56, .958), ncol=3,
               frameon=False, handlelength=1.7, columnspacing=1.25)
    stem = 'figure_2_effects_beta_2p5' if beta == 2.5 else 'supp_effects_beta_' + str(beta).replace('.', 'p')
    if stem.endswith('_0p0'):
        stem = 'supp_effects_beta_0'
    elif stem.endswith('_1p0'):
        stem = 'supp_effects_beta_1'
    save_fig(fig, out_dir, stem, dpi=dpi)


def render_regime(stud_cls, margin, out_dir, dpi=600):
    rows = [r for r in stud_cls if abs(r['margin'] - margin) < 1e-10]
    assert len(rows) == 324
    lookup = {(float(r['condition']['mu']), float(r['condition']['q']),
               float(r['condition']['beta_N']), r['condition']['mode']): r for r in rows}
    fig, axes = plt.subplots(4, 3, figsize=(5.45, 6.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=.15, right=.985, top=.86, bottom=.215, hspace=.37, wspace=.13)
    fills = [PLUM, OCHRE, '#E1E2E6', 'white']
    hatches = ['', '', '', '///']
    labels = ['Dissociation', 'Both materially rise', 'Material amplification rise ruled out', 'Unresolved']
    xslots = [0] + [i + .45 for i in range(1, 9)]
    counts = Counter()
    for ri, beta in enumerate(BETA):
        for ci, q in enumerate(Q):
            ax = axes[ri, ci]
            for mi, mode in enumerate(MODES):
                for xi, mu in enumerate(MU):
                    r = lookup[mu, q, beta, mode]
                    assert r['R_status'] == 'estimated' and r['B_status'] == 'estimated'
                    if r['R_lower'] > margin and r['B_upper'] < margin:
                        cat = 0
                    elif r['R_lower'] > margin and r['B_lower'] > margin:
                        cat = 1
                    elif r['R_upper'] <= margin:
                        cat = 2
                    else:
                        cat = 3
                    counts[labels[cat]] += 1
                    ax.add_patch(Rectangle((xslots[xi] - .5, mi - .5), 1, 1, facecolor=fills[cat],
                                           edgecolor='#94949B', lw=.30, hatch=hatches[cat]))
            ax.set_xlim(-.5, 8.95)
            ax.set_ylim(2.5, -.5)
            ax.axvline(.725, color='#626269', lw=.5)
            ax.set_yticks(range(3))
            ax.set_yticklabels(['Direct', 'Reweight', 'Both'])
            ax.set_xticks(xslots)
            ax.set_xticklabels(['0*'] + [f'{x:g}' for x in MU[1:]], rotation=67, ha='right', rotation_mode='anchor')
            ax.tick_params(length=0, pad=2.5, labelleft=(ci == 0), labelbottom=(ri == 3))
            for s in ax.spines.values():
                s.set_visible(False)
            if ci == 0:
                ax.text(0, 1.10, rf'$\beta_N={beta:g}$', transform=ax.transAxes, fontsize=8, va='bottom')
            if ri == 0:
                ax.set_title(rf'$q={q:g}$', pad=22)
    fig.text(.15, .985, f'Primary regimes at a {100 * margin:g} pp margin (studentized 95% bands)', fontsize=9, va='top')
    fig.text(.58, .125, r'Between-community mixing $\mu$', ha='center', fontsize=8)
    handles = [Patch(facecolor=fills[i], edgecolor='#94949B', lw=.4, hatch=hatches[i], label=labels[i]) for i in range(4)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .008), ncol=2, frameon=False,
               handlelength=1.25, columnspacing=1.25, labelspacing=.6)
    stem = 'figure_1_primary_regimes' if margin == 0.02 else 'supp_regimes_margin_' + str(margin).replace('.', 'p')
    save_fig(fig, out_dir, stem, dpi=dpi)
    print(f'  {stem} category counts: {dict(counts)}', flush=True)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()

    analysis = json.loads(ORIG_ANALYSIS.read_text(encoding='utf-8'))
    stud = analysis['methods']['studentized']
    indexed = {
        (float(r['condition']['mu']), float(r['condition']['q']), float(r['condition']['beta_N']),
         r['condition']['mode'], r['metric']): r
        for r in stud['estimates'] if r['family'] == 'primary' and r['kind'] == 'endpoint_threat_effect'
    }
    assert len(indexed) == 648
    # Common y-axis domains spanning ALL studentized 95% band endpoints (no clipping!)
    domains = {}
    for metric in METRICS:
        vals = [100.0 * r[b] for (_, _, _, _, me), r in indexed.items() if me == metric for b in ('lower', 'upper')]
        domains[metric] = (min(vals) - 1.0, max(vals) + 1.2)
    print(f"Studentized critical={stud['critical']:.5f}; common y-domains={domains}", flush=True)

    c02 = render_regime(stud['classifications'], 0.02, args.out_dir, dpi=args.dpi)
    assert c02 == {'Dissociation': 124, 'Both materially rise': 64, 'Material amplification rise ruled out': 94, 'Unresolved': 42}
    c01 = render_regime(stud['classifications'], 0.01, args.out_dir, dpi=args.dpi)
    assert c01 == {'Dissociation': 92, 'Both materially rise': 105, 'Material amplification rise ruled out': 75, 'Unresolved': 52}
    c05 = render_regime(stud['classifications'], 0.05, args.out_dir, dpi=args.dpi)
    assert c05 == {'Dissociation': 175, 'Both materially rise': 30, 'Material amplification rise ruled out': 107, 'Unresolved': 12}

    for beta in (2.5, 0.0, 0.5, 1.0):
        render_effects(indexed, domains, beta, args.out_dir, dpi=args.dpi)


if __name__ == '__main__':
    main()
