"""Generate publication-grade figures (300 dpi PNG + vector PDF) for the automotive
surface point-cloud completion manuscript, styled after the plot-is-all-you-need
gallery references (oa-geo-essd-17-965-2025-f05, raincloud-median-badges,
oa-tech-pone-0258309-f05).
"""
import csv, shutil, statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / 'experiments/shape_completion'
CTRL = EXP / 'reviewer_controls'
FIG_DIR = ROOT / 'figures'
FIG_DIR.mkdir(exist_ok=True)

# Unified scientific typography & minimalist style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'mathtext.fontset': 'dejavusans',
    'font.size': 9.0,
    'axes.titlesize': 10.0,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.2,
    'axes.linewidth': 0.8,
    'axes.edgecolor': '#222222',
    'xtick.color': '#222222',
    'ytick.color': '#222222',
    'text.color': '#1A1A1A',
    'axes.grid': True,
    'grid.color': '#E6E6E6',
    'grid.linewidth': 0.6,
    'grid.linestyle': '-',
    'axes.axisbelow': True,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Cohesive muted scientific palette (colorblind-friendly)
C = {
    'input':    '#8D99AE',
    'pn512':    '#2B5C8F',
    'pnvar':    '#1B998B',
    'gt':       '#E07A5F',
    'gt_fps':   '#B5384B',
    'pcn512':   '#7B6D8D',
    'pcnvar':   '#A68A64',
    'routed':   '#264653',
    'accent':   '#F4A261',
    'bg_shade': '#F2F5F8',
}


def load_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def style_ax(ax, top_right_off=True):
    if top_right_off:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    ax.tick_params(direction='out', length=3.5, width=0.8)


def save_fig(fig, name):
    fig.savefig(FIG_DIR / f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(FIG_DIR / f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {name}.png & .pdf', flush=True)


# ---------------------------------------------------------------------------
# Fig 1: Clean vector framework schematic
# ---------------------------------------------------------------------------
def plot_fig01_framework():
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.0)
    ax.axis('off')

    def box(x, y, w, h, title, lines, edge='#264653', face='#FFFFFF', title_bg=None):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.10',
            linewidth=1.2, edgecolor=edge, facecolor=face, zorder=2
        )
        ax.add_patch(rect)
        if title_bg:
            hdr = patches.FancyBboxPatch(
                (x, y + h - 0.34), w, 0.34, boxstyle='round,pad=0.06,rounding_size=0.08',
                linewidth=0, facecolor=title_bg, zorder=3
            )
            ax.add_patch(hdr)
            ax.text(x + w / 2, y + h - 0.17, title, ha='center', va='center',
                    fontsize=8.8, fontweight='bold', color='white', zorder=4)
            ty = y + h - 0.54
        else:
            ax.text(x + w / 2, y + h - 0.22, title, ha='center', va='center',
                    fontsize=8.8, fontweight='bold', color=edge, zorder=4)
            ty = y + h - 0.48
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, ty - i * 0.24, ln, ha='center', va='center',
                    fontsize=7.8, color='#333333', zorder=4)

    def arrow(x1, y1, x2, y2, color='#4A5568'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='-|>,head_width=0.22,head_length=0.32',
                                    color=color, lw=1.25), zorder=5)

    # Column labels
    for cx, lbl in [(1.35, '1. Partial observations'), (4.65, '2. Completion branches'), (8.65, '3. Routing & evaluation')]:
        ax.text(cx, 3.82, lbl, ha='center', va='center', fontsize=9.2, fontweight='bold', color='#1A1A1A')

    # Column 1: Three protocols
    box(0.15, 2.55, 2.40, 0.98, 'Single-view occlusion',
        ['64×64 orthographic z-buffer', 'n ∈ {128..768, 1024} pts'], edge='#5C6B73', face='#F8FAFC')
    box(0.15, 1.38, 2.40, 0.98, 'Full-surface sparse',
        ['Uniform area subsampling', 'n ∈ {128..768, 1024} pts'], edge='#5C6B73', face='#F8FAFC')
    box(0.15, 0.20, 2.40, 0.98, 'Local patch removal',
        ['Euclidean quantile removed', 'ρ ∈ {10%, 25%, 40%} at n=512'], edge='#5C6B73', face='#F8FAFC')

    # Column 2: Completion branches
    box(3.20, 2.02, 2.95, 1.52, 'Fixed-slot global decoders',
        ['PointNet (9.62M) & PCN-Lite (1.39M)',
         'Global pooling → 1,024 output slots',
         'Fixed-512 vs. mixed 256/512 training',
         'Strong hole filling when n ≥ n_min'], edge=C['pn512'], face='#F5F9FC', title_bg=C['pn512'])

    box(3.20, 0.20, 2.95, 1.52, 'Anchored-residual Transformer',
        ['Compact GeoTransformer (1.14M)',
         '128 anchors (index or FPS) × 16-NN',
         'Anchor + coarse/fine offsets (768/1024)',
         'Robust extrapolation when n < n_min'], edge=C['gt'], face='#FDF7F5', title_bg=C['gt'])

    # Column 3: Router & Output
    box(6.95, 2.02, 3.35, 1.52, 'Validation-selected density router',
        ['Branch m*(n) selected on val CD-L1 only',
         'n < n_min (e.g. 256) → Anchored branch',
         'n ≥ n_min (e.g. 512) → Global branch',
         'Zero routing params (10.76M stored)'], edge=C['routed'], face='#F2F7F7', title_bg=C['routed'])

    box(6.95, 0.20, 3.35, 1.52, 'Multi-scale geometric evaluation',
        ['Point-set: CD-L1, F(0.02), F(0.05)',
         'Surface: Pred→Mesh & Mesh→Pred (P95)',
         'Controls: Track A, 6 views, noise σ≤0.01',
         'Stats: 3 seeds, cluster bootstrap, grouped'], edge='#333333', face='#FAFAFA', title_bg='#333333')

    # Arrows
    for y in [3.04, 1.87, 0.69]:
        arrow(2.61, y, 3.14, 2.78 if y >= 1.87 else 0.96)
    arrow(2.61, 1.87, 3.14, 0.96)
    arrow(6.21, 2.78, 6.89, 2.78, C['pn512'])
    arrow(6.21, 0.96, 6.89, 2.52, C['gt'])
    arrow(8.62, 1.96, 8.62, 1.78, C['routed'])

    save_fig(fig, 'fig01_framework')


# ---------------------------------------------------------------------------
# Fig 2: Main 7-condition benchmark (Original + PointNet-Var + PCN-Lite + FPS)
# ---------------------------------------------------------------------------
def plot_fig02_main_benchmark():
    ms = load_csv(EXP / 'multiseed_metrics_summary.csv')
    ms_lu = {(r['condition'], r['model']): r for r in ms}
    ret = load_csv(CTRL / 'exp1_exp6_retrained_metrics.csv')
    abl = load_csv(CTRL / 'exp7_geotransformer_ablations.csv')

    conds = [
        ('view1_256', 'View\n256'),
        ('sparse256', 'Sparse\n256'),
        ('view1_512', 'View\n512'),
        ('sparse512', 'Sparse\n512'),
        ('block10', 'Patch\n10%'),
        ('block25', 'Patch\n25%'),
        ('block40', 'Patch\n40%'),
    ]
    x = np.arange(len(conds))

    def get_retrained(model, metric='cd_l1'):
        m, s = [], []
        for k, _ in conds:
            vs = [float(r[metric]) for r in ret if r['model'] == model and r['condition'] == k]
            m.append(np.mean(vs)); s.append(np.std(vs, ddof=1))
        return np.array(m), np.array(s)

    def get_fps(metric='cd_l1'):
        m, s = [], []
        for k, _ in conds:
            vs = [float(r[metric]) for r in abl if r['variant'] == 'fps_anchors' and r['condition'] == k]
            m.append(np.mean(vs)); s.append(np.std(vs, ddof=1))
        return np.array(m), np.array(s)

    def get_ms(model, col_m, col_s):
        return (np.array([float(ms_lu[(k, model)][col_m]) for k, _ in conds]),
                np.array([float(ms_lu[(k, model)][col_s]) for k, _ in conds]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={'wspace': 0.22})

    # Regime shading for n=256 (x in [-0.45, 1.45])
    for ax in (ax1, ax2):
        ax.axvspan(-0.45, 1.45, color='#F3F6FA', zorder=0)
        ax.axvline(1.45, color='#B8C4D0', lw=0.9, ls='--', zorder=1)
        style_ax(ax)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in conds])

    # Panel (a): CD-L1
    series_a = [
        ('Raw input',             *get_ms('input', 'cd_l1_mean', 'cd_l1_sd'),          C['input'],  'o', ':',  1.4, 4.5),
        ('PointNet (512-train)',  *get_ms('pointnet', 'cd_l1_mean', 'cd_l1_sd'),       C['pn512'],  's', '-',  1.8, 5.2),
        ('PCN-Lite (512-train)',  *get_retrained('pcnlite_512', 'cd_l1'),              C['pcn512'], '^', '--', 1.5, 4.8),
        ('GeoTransformer (idx)',  *get_ms('geotransformer', 'cd_l1_mean', 'cd_l1_sd'), C['gt'],     'D', '-',  1.8, 5.0),
        ('GeoTransformer (FPS)',  *get_fps('cd_l1'),                                   C['gt_fps'], 'v', '-',  1.7, 5.2),
        ('PointNet-Var (256/512)',*get_retrained('pointnet_var', 'cd_l1'),             C['pnvar'],  'o', '-',  2.0, 5.5),
    ]
    for lbl, ym, ys, col, mk, ls, lw, ms_sz in series_a:
        ax1.errorbar(x, ym, yerr=ys, label=lbl, color=col, marker=mk, ls=ls, lw=lw,
                     markersize=ms_sz, capsize=2.2, elinewidth=0.9, markeredgecolor='white', markeredgewidth=0.5, zorder=3)

    # Highlight routed points (fixed-512 router) with open star/ring
    rt_m, _ = get_ms('routed', 'cd_l1_mean', 'cd_l1_sd')
    ax1.scatter(x, rt_m, marker='*', s=105, color=C['routed'], edgecolor='white', linewidth=0.6,
                label='Routed (512-train pair)', zorder=6)

    ax1.text(0.5, 0.166, 'n = 256\n(extrapolation)', ha='center', va='top', fontsize=7.8, color='#4A5568', style='italic')
    ax1.text(4.0, 0.166, 'n = 512 (in-cardinality & patch voids)', ha='center', va='top', fontsize=7.8, color='#4A5568', style='italic')
    ax1.set_ylabel('Chamfer-L1 (normalized units, lower is better)')
    ax1.set_ylim(0.050, 0.175)
    ax1.text(-0.12, 1.04, '(a)', transform=ax1.transAxes, fontsize=11, fontweight='bold')

    # Panel (b): F-score @ 0.05
    series_b = [
        ('Raw input',             *get_ms('input', 'fscore_0.05_mean', 'fscore_0.05_sd'),          C['input'],  'o', ':',  1.4, 4.5),
        ('PointNet (512-train)',  *get_ms('pointnet', 'fscore_0.05_mean', 'fscore_0.05_sd'),       C['pn512'],  's', '-',  1.8, 5.2),
        ('PCN-Lite (512-train)',  *get_retrained('pcnlite_512', 'f05'),                            C['pcn512'], '^', '--', 1.5, 4.8),
        ('GeoTransformer (idx)',  *get_ms('geotransformer', 'fscore_0.05_mean', 'fscore_0.05_sd'), C['gt'],     'D', '-',  1.8, 5.0),
        ('GeoTransformer (FPS)',  *get_fps('f05'),                                                 C['gt_fps'], 'v', '-',  1.7, 5.2),
        ('PointNet-Var (256/512)',*get_retrained('pointnet_var', 'f05'),                           C['pnvar'],  'o', '-',  2.0, 5.5),
    ]
    for lbl, ym, ys, col, mk, ls, lw, ms_sz in series_b:
        ax2.errorbar(x, ym, yerr=ys, label=lbl, color=col, marker=mk, ls=ls, lw=lw,
                     markersize=ms_sz, capsize=2.2, elinewidth=0.9, markeredgecolor='white', markeredgewidth=0.5, zorder=3)
    rt_f, _ = get_ms('routed', 'fscore_0.05_mean', 'fscore_0.05_sd')
    ax2.scatter(x, rt_f, marker='*', s=105, color=C['routed'], edgecolor='white', linewidth=0.6, zorder=6)

    ax2.set_ylabel('F-score at τ = 0.05 (higher is better)')
    ax2.set_ylim(0.50, 0.92)
    ax2.text(-0.12, 1.04, '(b)', transform=ax2.transAxes, fontsize=11, fontweight='bold')

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.09),
               ncol=4, frameon=False, columnspacing=1.3, handletextpad=0.5)
    save_fig(fig, 'fig02_main_benchmark')


# ---------------------------------------------------------------------------
# Fig 3: Continuous input-cardinality sweep (128..768) — KILLER THRESHOLD PLOT
# ---------------------------------------------------------------------------
def plot_fig03_cardinality_threshold():
    orig = load_csv(CTRL / 'exp4_cardinality_sweep_orig.csv')
    pnv = load_csv(CTRL / 'exp4_cardinality_sweep_pnvar.csv')
    Ns = [128, 192, 256, 320, 384, 448, 512, 640, 768]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True, gridspec_kw={'wspace': 0.14})
    for idx, (mode, title, tag) in enumerate([('view', 'Single-view orthographic', '(a)'), ('sparse', 'Full-surface sparse', '(b)')]):
        ax = axes[idx]
        style_ax(ax)

        # Shaded collapse zones
        ax.axvspan(115, 256, color='#FCEAE6', alpha=0.55, zorder=0)
        ax.axvspan(256, 512, color='#EDF3F9', alpha=0.65, zorder=0)
        ax.axvline(256, color=C['pnvar'], ls='--', lw=1.0, alpha=0.8, zorder=1)
        ax.axvline(512, color=C['pn512'], ls='--', lw=1.0, alpha=0.8, zorder=1)

        def stats_orig(col):
            m, s = [], []
            for n in Ns:
                vs = [float(r[col]) for r in orig if r['mode'] == mode and int(r['n_input']) == n]
                m.append(np.mean(vs)); s.append(np.std(vs, ddof=1))
            return np.array(m), np.array(s)

        def stats_pnv():
            m, s = [], []
            for n in Ns:
                vs = [float(r['cd_l1']) for r in pnv if r['mode'] == mode and int(r['n_input']) == n]
                m.append(np.mean(vs)); s.append(np.std(vs, ddof=1))
            return np.array(m), np.array(s)

        inp_m, inp_s = stats_orig('input')
        pn_m, pn_s = stats_orig('pointnet')
        gt_m, gt_s = stats_orig('geotransformer')
        pv_m, pv_s = stats_pnv()

        ax.plot(Ns, inp_m, color=C['input'], ls=':', lw=1.4, marker='o', ms=3.8, label='Raw input')
        ax.plot(Ns, pn_m, color=C['pn512'], ls='-', lw=2.1, marker='s', ms=4.8, markeredgecolor='white', markeredgewidth=0.5, label='PointNet (n_min = 512)')
        ax.fill_between(Ns, pn_m - pn_s, pn_m + pn_s, color=C['pn512'], alpha=0.14)
        ax.plot(Ns, pv_m, color=C['pnvar'], ls='-', lw=2.1, marker='o', ms=4.8, markeredgecolor='white', markeredgewidth=0.5, label='PointNet-Var (n_min = 256)')
        ax.fill_between(Ns, pv_m - pv_s, pv_m + pv_s, color=C['pnvar'], alpha=0.14)
        ax.plot(Ns, gt_m, color=C['gt'], ls='-', lw=2.1, marker='D', ms=4.6, markeredgecolor='white', markeredgewidth=0.5, label='GeoTransformer (anchored)')
        ax.fill_between(Ns, gt_m - gt_s, gt_m + gt_s, color=C['gt'], alpha=0.14)

        # Direct annotations (ESSD style)
        ax.text(262, 0.155, '$n_{\\mathrm{min}} = 256$\n(PointNet-Var)', fontsize=7.6, color=C['pnvar'], va='top', fontweight='bold')
        ax.text(518, 0.155, '$n_{\\mathrm{min}} = 512$\n(PointNet-512)', fontsize=7.6, color=C['pn512'], va='top', fontweight='bold')
        ax.annotate('Both PointNet variants\ndegrade below $n_{\\mathrm{min}}$', xy=(132, pv_m[0]), xytext=(268, 0.114),
                    fontsize=7.4, color='#8B2635',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.82),
                    arrowprops=dict(arrowstyle='->', color='#8B2635', lw=0.95, connectionstyle='arc3,rad=0.14'))

        ax.set_title(title, pad=8)
        ax.set_xlabel('Input point count n')
        ax.set_xlim(115, 785)
        ax.set_xticks([128, 256, 384, 512, 640, 768])
        ax.set_ylim(0.048, 0.160)
        ax.text(-0.08, 1.04, tag, transform=ax.transAxes, fontsize=11, fontweight='bold')

    axes[0].set_ylabel('Chamfer-L1 (mean ± SD across 3 seeds)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False)
    save_fig(fig, 'fig03_cardinality_threshold')


# ---------------------------------------------------------------------------
# Fig 4: Raincloud per-vehicle distributions (raincloud-median-badges style!)
# ---------------------------------------------------------------------------
def plot_fig04_vehicle_raincloud():
    pm = load_csv(EXP / 'per_mesh_error_analysis.csv')
    panels = [
        ('view1_256', 'Single view, 256', '(a)'),
        ('sparse256', 'Full surface, 256', '(b)'),
        ('view1_512', 'Single view, 512', '(c)'),
        ('block40',   'Patch removal, 40%', '(d)'),
    ]
    cols = [
        ('input_cd_l1', 'Input', C['input']),
        ('pointnet_cd_l1', 'PointNet\n(512)', C['pn512']),
        ('geotransformer_cd_l1', 'GeoT', C['gt']),
        ('routed_cd_l1', 'Routed', C['routed']),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.2), gridspec_kw={'hspace': 0.34, 'wspace': 0.22})
    rng = np.random.default_rng(42)

    for ax, (cond, title, tag) in zip(axes.flat, panels):
        style_ax(ax)
        sub = [r for r in pm if r['condition'] == cond]
        for idx, (col, lbl, color) in enumerate(cols):
            vals = np.array([float(r[col]) for r in sub])
            med = float(np.median(vals))
            # Jittered raw points on left
            jitter = rng.uniform(-0.26, -0.07, size=len(vals))
            ax.scatter(idx + jitter, vals, s=7, color=color, alpha=0.45, edgecolors='none', zorder=2)
            # Half-violin KDE on right
            kde = gaussian_kde(vals)
            grid = np.linspace(vals.min() - 0.002, vals.max() + 0.002, 160)
            dens = kde(grid)
            dens = dens / dens.max() * 0.30
            ax.fill_betweenx(grid, idx + 0.03, idx + 0.03 + dens, color=color, alpha=0.68, edgecolor=color, lw=0.7, zorder=3)
            # Crisp white median badge (raincloud-median-badges signature!)
            ax.scatter([idx + 0.03], [med], s=300, facecolor='white', edgecolor='#1A1A1A', lw=1.1, zorder=5)
            ax.text(idx + 0.03, med, f'{med:.3f}'[1:], ha='center', va='center',
                    fontsize=6.2, fontweight='bold', color='#1A1A1A', zorder=6)

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c[1] for c in cols])
        ax.set_title(title, pad=6)
        ax.set_ylabel('Chamfer-L1 (n = 141 vehicles)')
        ax.text(-0.12, 1.04, tag, transform=ax.transAxes, fontsize=10.5, fontweight='bold')

    save_fig(fig, 'fig04_vehicle_raincloud')


# ---------------------------------------------------------------------------
# Fig 5: Track A generalization + Fixed-view sensitivity (2-panel ESSD style)
# ---------------------------------------------------------------------------
def plot_fig05_track_a_and_views():
    ta = load_csv(EXP / 'track_a_metrics.csv')
    fv = load_csv(EXP / 'fixed_view_summary.csv')

    conds = [('view1_256', 'View\n256'), ('sparse256', 'Sparse\n256'), ('view1_512', 'View\n512'),
             ('sparse512', 'Sparse\n512'), ('block10', 'Patch\n10%'), ('block25', 'Patch\n25%'), ('block40', 'Patch\n40%')]
    views = ['front', 'rear', 'left', 'right', 'top', 'oblique']
    vlbls = ['Front', 'Rear', 'Left', 'Right', 'Top', 'Oblique']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), gridspec_kw={'wspace': 0.22})

    # Panel (a): Track A
    style_ax(ax1)
    x1 = np.arange(len(conds))
    ax1.axvspan(-0.45, 1.45, color='#F3F6FA', zorder=0)
    ax1.axvline(1.45, color='#B8C4D0', lw=0.9, ls='--', zorder=1)
    for model, lbl, col, mk, ls in [
        ('input', 'Raw input', C['input'], 'o', ':'),
        ('pointnet', 'PointNet (512)', C['pn512'], 's', '-'),
        ('geotransformer', 'GeoTransformer', C['gt'], 'D', '-'),
    ]:
        ym = [np.mean([float(r['cd_l1']) for r in ta if r['condition'] == k and r['model'] == model]) for k, _ in conds]
        ys = [np.std([float(r['cd_l1']) for r in ta if r['condition'] == k and r['model'] == model], ddof=1) for k, _ in conds]
        ax1.errorbar(x1, ym, yerr=ys, label=lbl, color=col, marker=mk, ls=ls, lw=1.8, ms=5.0,
                     capsize=2.2, markeredgecolor='white', markeredgewidth=0.5, zorder=3)
    rt_m = [np.mean([float(r['cd_l1']) for r in ta if r['condition'] == k and r['model'] == 'routed']) for k, _ in conds]
    ax1.scatter(x1, rt_m, marker='*', s=105, color=C['routed'], edgecolor='white', lw=0.6, label='Routed', zorder=6)
    ax1.set_xticks(x1); ax1.set_xticklabels([l for _, l in conds])
    ax1.set_ylabel('Chamfer-L1 (Track A, 50 meshes)')
    ax1.set_title('Reserved Track A mesh set', pad=7)
    ax1.text(-0.11, 1.04, '(a)', transform=ax1.transAxes, fontsize=11, fontweight='bold')

    # Panel (b): Fixed views at n=256
    style_ax(ax2)
    x2 = np.arange(len(views))
    ax2.axvspan(1.55, 3.45, color='#FCEAE6', alpha=0.55, zorder=0)
    fv_lu = {(r['view'], r['model']): r for r in fv}
    for model, lbl, col, mk, ls in [
        ('input', 'Raw input', C['input'], 'o', ':'),
        ('pointnet', 'PointNet (512)', C['pn512'], 's', '-'),
        ('geotransformer', 'GeoTransformer / Routed', C['gt'], 'D', '-'),
    ]:
        ym = [float(fv_lu[(v, model)]['cd_l1_mean']) for v in views]
        ys = [float(fv_lu[(v, model)]['cd_l1_sd']) for v in views]
        ax2.errorbar(x2, ym, yerr=ys, label=lbl, color=col, marker=mk, ls=ls, lw=1.8, ms=5.2,
                     capsize=2.5, markeredgecolor='white', markeredgewidth=0.5, zorder=3)
    ax2.text(2.5, 0.1365, 'Side views (opposite flank occluded)', ha='center', va='top', fontsize=7.6, color='#8B2635', style='italic')
    ax2.set_xticks(x2); ax2.set_xticklabels(vlbls)
    ax2.set_ylabel('Chamfer-L1 at $n = 256$ (mean ± SD)')
    ax2.set_title('Six fixed orthographic viewpoints', pad=7)
    ax2.set_ylim(0.065, 0.140)
    ax2.text(-0.11, 1.04, '(b)', transform=ax2.transAxes, fontsize=11, fontweight='bold')

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=False)
    save_fig(fig, 'fig05_track_a_and_views')


# ---------------------------------------------------------------------------
# Fig 6: Noise robustness small multiples with empirical slopes
# ---------------------------------------------------------------------------
def plot_fig06_noise_robustness():
    nr = load_csv(EXP / 'noise_robustness_summary.csv')
    conds = [
        ('view256', 'View 256'), ('view512', 'View 512'),
        ('sparse256', 'Sparse 256'), ('sparse512', 'Sparse 512'),
        ('block10', 'Patch 10%'), ('block25', 'Patch 25%'), ('block40', 'Patch 40%'),
    ]
    sigmas = [0.0, 0.002, 0.005, 0.010]
    lu = {(r['condition'], float(r['noise_sigma']), r['model']): (float(r['cd_l1_mean']), float(r['cd_l1_sd'])) for r in nr}

    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.2), gridspec_kw={'hspace': 0.36, 'wspace': 0.28})
    for idx, (c, title) in enumerate(conds):
        ax = axes.flat[idx]
        style_ax(ax)
        slopes = []
        for model, lbl, col, mk, ls in [
            ('input', 'Raw input', C['input'], 'o', ':'),
            ('pointnet', 'PointNet (512)', C['pn512'], 's', '-'),
            ('geotransformer', 'GeoTransformer', C['gt'], 'D', '-'),
        ]:
            ym = [lu[(c, s, model)][0] for s in sigmas]
            ys = [lu[(c, s, model)][1] for s in sigmas]
            sl = (ym[-1] - ym[0]) / 0.01
            slopes.append((lbl.split()[0], sl, col))
            ax.errorbar(sigmas, ym, yerr=ys, label=lbl, color=col, marker=mk, ls=ls,
                        lw=1.6, ms=4.0, capsize=2.0, elinewidth=0.8, markeredgecolor='white', markeredgewidth=0.4)
        ax.set_title(title, pad=5, fontsize=9.2)
        ax.set_xticks([0, 0.005, 0.010])
        ax.set_xticklabels(['0', '0.005', '0.010'])
        if idx >= 4:
            ax.set_xlabel('Noise σ')
        if idx in (0, 4):
            ax.set_ylabel('Chamfer-L1')
        # Compact slope annotation inside panel
        stxt = f's: Inp {slopes[0][1]:.2f} | PN {slopes[1][1]:.2f} | GT {slopes[2][1]:.2f}'
        ax.text(0.04, 0.05, stxt, transform=ax.transAxes, fontsize=6.6, color='#444444',
                bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='#DDDDDD', alpha=0.88))

    # Use 8th panel cleanly for legend + note
    ax_leg = axes.flat[7]
    ax_leg.axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc='center', frameon=False, fontsize=9.2, handlelength=2.2)
    ax_leg.text(0.5, 0.16, 's = [CD(0.01) − CD(0)] / 0.01\n(linear sensitivity slope)',
                ha='center', va='center', fontsize=7.6, color='#555555', style='italic', transform=ax_leg.transAxes)
    save_fig(fig, 'fig06_noise_robustness')


# ---------------------------------------------------------------------------
# Fig 7: Copy/retain high-res 3D spatial point-to-mesh error map
# ---------------------------------------------------------------------------
def copy_fig07_surface_maps():
    src = EXP / 'figures_final/mesh_error_examples.png'
    shutil.copy2(src, FIG_DIR / 'fig07_surface_error_maps.png')
    print('Copied fig07_surface_error_maps.png', flush=True)


# ---------------------------------------------------------------------------
# Fig 8: Comprehensive component ablations + relative-coord bootstrap CI
# ---------------------------------------------------------------------------
def plot_fig08_component_ablations():
    abl = load_csv(CTRL / 'exp7_geotransformer_ablations.csv')
    ms = load_csv(EXP / 'multiseed_metrics_summary.csv')
    ms_lu = {(r['condition'], r['model']): float(r['cd_l1_mean']) for r in ms}

    variants = [
        ('fps_anchors',   'FPS anchors (K=128)'),
        ('no_self_attn',  'No self-attention'),
        ('no_cross_attn', 'No cross-attention'),
        ('anchors_256',   'K = 256 anchors'),
        ('anchors_64',    'K = 64 anchors'),
        ('no_residual',   'No residual (abs. XYZ)'),
    ]
    focus = [
        ('view1_256', 'View 256', C['gt'], 'o', -0.22),
        ('view1_512', 'View 512', C['pn512'], 's', 0.0),
        ('block40',   'Patch 40%', C['routed'], 'D', 0.22),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={'width_ratios': [1.35, 1.0], 'wspace': 0.30})

    # Panel (a): Δ CD-L1 relative to full GeoTransformer (oa-tech-pone-0258309-f05 dot-interval style)
    style_ax(ax1)
    ax1.axvline(0.0, color='#333333', lw=1.0, ls='--', zorder=1)
    ax1.axvspan(-0.0075, 0.0, color='#EDF7F4', alpha=0.65, zorder=0)
    y_pos = np.arange(len(variants))
    for k_cond, lbl, col, mk, dy in focus:
        base = ms_lu[(k_cond, 'geotransformer')]
        deltas, sds = [], []
        for v, _ in variants:
            vals = [float(r['cd_l1']) - base for r in abl if r['variant'] == v and r['condition'] == k_cond]
            deltas.append(np.mean(vals)); sds.append(np.std(vals, ddof=1))
        ax1.errorbar(deltas, y_pos + dy, xerr=sds, fmt=mk, color=col, label=lbl,
                     ms=5.6, lw=1.3, capsize=2.2, markeredgecolor='white', markeredgewidth=0.5, zorder=4)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in variants])
    ax1.invert_yaxis()
    ax1.set_xlabel('Δ CD-L1 vs. full GeoTransformer (negative = better)')
    ax1.set_title('Component & anchor-sampling ablations', pad=7)
    ax1.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#E0E0E0')
    ax1.text(-0.24, 1.04, '(a)', transform=ax1.transAxes, fontsize=11, fontweight='bold')

    # Panel (b): Relative-coordinate ablation 95% vehicle bootstrap CI (from per_mesh_error_analysis.csv)
    pm = load_csv(EXP / 'per_mesh_error_analysis.csv')
    conds_b = [
        ('view1_256', 'View 256'), ('view1_512', 'View 512'),
        ('sparse256', 'Sparse 256'), ('sparse512', 'Sparse 512'),
        ('block10', 'Patch 10%'), ('block25', 'Patch 25%'), ('block40', 'Patch 40%'),
    ]
    style_ax(ax2)
    ax2.axvline(0.0, color='#333333', lw=1.0, ls='--', zorder=1)
    rng = np.random.default_rng(123)
    means_b, lo_b, hi_b = [], [], []
    for k_cond, _ in conds_b:
        arr = np.array([
            float(r['transformer_no_relative_cd_l1']) - float(r['geotransformer_cd_l1'])
            for r in pm if r['condition'] == k_cond
        ])
        boots = rng.choice(arr, size=(3000, len(arr)), replace=True).mean(axis=1)
        means_b.append(float(np.mean(arr)))
        lo_b.append(float(np.percentile(boots, 2.5)))
        hi_b.append(float(np.percentile(boots, 97.5)))

    yb = np.arange(len(conds_b))
    for i in range(len(conds_b)):
        crosses = (lo_b[i] <= 0 <= hi_b[i])
        col = '#8D99AE' if crosses else C['gt_fps']
        ax2.plot([lo_b[i] * 1e3, hi_b[i] * 1e3], [yb[i], yb[i]], color=col, lw=2.0, zorder=3)
        ax2.scatter([means_b[i] * 1e3], [yb[i]], color=col, s=38, edgecolor='white', lw=0.6, zorder=4)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([l for _, l in conds_b])
    ax2.invert_yaxis()
    ax2.set_xticks([-1.0, -0.5, 0.0, 0.5])
    ax2.set_xlabel('$\\Delta$ CD-L1 ($\\times 10^{-3}$): no-relative − full (95% CI)')
    ax2.set_title('Relative-coordinate channel ablation', pad=7)
    ax2.text(-0.20, 1.04, '(b)', transform=ax2.transAxes, fontsize=11, fontweight='bold')

    save_fig(fig, 'fig08_component_ablations')


# ---------------------------------------------------------------------------
# Fig 9: Near-duplicate split robustness (Cleveland dumbbell plot — super crisp!)
# ---------------------------------------------------------------------------
def plot_fig09_split_robustness():
    gs = load_csv(EXP / 'group_split_comparison_summary.csv')
    lu = {(r['condition'], r['model']): r for r in gs}
    conds = [
        ('view1_256', 'View 256'), ('sparse256', 'Sparse 256'),
        ('view1_512', 'View 512'), ('sparse512', 'Sparse 512'),
        ('block10', 'Patch 10%'), ('block25', 'Patch 25%'), ('block40', 'Patch 40%'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=True, gridspec_kw={'wspace': 0.16})
    y = np.arange(len(conds))
    for ax, (model, title, col, tag) in zip(axes, [
        ('pointnet', 'PointNet (512)', C['pn512'], '(a)'),
        ('geotransformer', 'GeoTransformer', C['gt'], '(b)'),
        ('routed', 'Validation-selected route', C['routed'], '(c)'),
    ]):
        style_ax(ax)
        for i, (k, _) in enumerate(conds):
            r = lu[(k, model)]
            rm, rs = float(r['random_mean']), float(r['random_sd_across_seeds'])
            gm, gs_sd = float(r['grouped_mean']), float(r['grouped_sd_across_seeds'])
            ax.plot([rm, gm], [i, i], color='#CCCCCC', lw=1.8, zorder=2)
            ax.errorbar(rm, i - 0.13, xerr=rs, fmt='o', color=col, alpha=0.55, ms=5.0, capsize=2.0,
                        label='Random split' if i == 0 else None, zorder=3)
            ax.errorbar(gm, i + 0.13, xerr=gs_sd, fmt='s', color=col, ms=5.0, capsize=2.0,
                        markeredgecolor='#1A1A1A', markeredgewidth=0.5,
                        label='Grouped split (RMS<0.005)' if i == 0 else None, zorder=4)
        ax.set_title(title, pad=7)
        ax.set_xlabel('Chamfer-L1 (mean ± SD)')
        ax.text(-0.08, 1.05, tag, transform=ax.transAxes, fontsize=10.5, fontweight='bold')
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([l for _, l in conds])
    axes[0].invert_yaxis()
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)
    save_fig(fig, 'fig09_split_robustness')


if __name__ == '__main__':
    plot_fig01_framework()
    plot_fig02_main_benchmark()
    plot_fig03_cardinality_threshold()
    plot_fig04_vehicle_raincloud()
    plot_fig05_track_a_and_views()
    plot_fig06_noise_robustness()
    copy_fig07_surface_maps()
    plot_fig08_component_ablations()
    plot_fig09_split_robustness()
    print('All 9 publication figures generated in figures/!')
