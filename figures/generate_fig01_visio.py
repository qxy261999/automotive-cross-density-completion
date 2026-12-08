"""Generate a crisp Visio-style minimalist black-and-white technical roadmap for Fig. 1."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'mathtext.fontset': 'dejavusans',
    'axes.edgecolor': '#000000',
    'figure.facecolor': '#FFFFFF',
    'axes.facecolor': '#FFFFFF',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

fig, ax = plt.subplots(figsize=(13.2, 6.2), dpi=300)
ax.set_xlim(0, 13.2)
ax.set_ylim(0, 6.2)
ax.axis('off')


def draw_group(x, y, w, h, title):
    rect = Rectangle((x, y), w, h, facecolor='#FAFAFA', edgecolor='#555555',
                     linewidth=0.95, linestyle=(0, (4, 2.5)), zorder=1)
    ax.add_patch(rect)
    tag_h = 0.34
    tag = Rectangle((x, y + h - tag_h), w, tag_h, facecolor='#EAEAEA',
                    edgecolor='#000000', linewidth=0.95, zorder=2)
    ax.add_patch(tag)
    ax.text(x + w / 2, y + h - tag_h / 2, title, ha='center', va='center',
            fontsize=8.8, fontweight='bold', color='#000000', zorder=3)


def draw_box(x, y, w, h, title, subtitle=None, fill='#FFFFFF', lw=1.2, title_fs=8.4, sub_fs=7.4):
    box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.04',
                         facecolor=fill, edgecolor='#000000', linewidth=lw, zorder=4)
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.68, title, ha='center', va='center',
                fontsize=title_fs, fontweight='bold', color='#000000', zorder=5)
        ax.text(x + w / 2, y + h * 0.29, subtitle, ha='center', va='center',
                fontsize=sub_fs, color='#1A1A1A', linespacing=1.22, zorder=5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center',
                fontsize=title_fs, fontweight='bold', color='#000000', linespacing=1.2, zorder=5)


def draw_diamond(cx, cy, rw, rh, text, fs=7.8):
    pts = [(cx, cy + rh), (cx + rw, cy), (cx, cy - rh), (cx - rw, cy)]
    poly = Polygon(pts, closed=True, facecolor='#FFFFFF', edgecolor='#000000',
                   linewidth=1.3, zorder=4)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
            fontweight='bold', color='#000000', linespacing=1.18, zorder=5)


def draw_ortho_arrow(points, lw=1.15, ls='-', label=None, label_pos=None, label_ha='center', label_va='bottom'):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color='#000000', linewidth=lw, linestyle=ls,
                solid_capstyle='butt', solid_joinstyle='miter', zorder=6)
    ax.annotate(
        '', xy=points[-1], xytext=points[-2],
        arrowprops=dict(arrowstyle='-|>,head_length=0.45,head_width=0.22',
                        color='#000000', lw=lw, ls=ls, shrinkA=0, shrinkB=0),
        zorder=7
    )
    if label and label_pos:
        ax.text(label_pos[0], label_pos[1], label, ha=label_ha, va=label_va,
                fontsize=7.3, fontweight='bold', color='#000000',
                bbox=dict(facecolor='#FFFFFF', edgecolor='none', pad=1.0), zorder=8)


# =========================================================================
# STAGE 1: DATA & PREPROCESSING (x: 0.15 .. 2.38)
# =========================================================================
draw_group(0.15, 0.55, 2.23, 5.45, '1. Data & Splits')

draw_box(0.28, 4.58, 1.97, 0.90,
         'Audited Meshes',
         '500 primary + 50 Track A\n(watertight topology)')
draw_box(0.28, 3.35, 1.97, 0.90,
         'Surface Sampling',
         'Area-weighted sampling\n' + r'$|S|=4096,\;|Q|=1024$')
draw_box(0.28, 2.12, 1.97, 0.90,
         'Normalization',
         'Unit-sphere transform\n' + r'$\tilde{x}=(x-c)/s$')
draw_box(0.28, 0.80, 1.97, 0.98,
         'Partition Audit',
         '3 seeds (17, 23, 41)\n+ near-dup clusters')

draw_ortho_arrow([(1.26, 4.58), (1.26, 4.27)])
draw_ortho_arrow([(1.26, 3.35), (1.26, 3.04)])
draw_ortho_arrow([(1.26, 2.12), (1.26, 1.80)])

# =========================================================================
# STAGE 2: PARTIAL-OBSERVATION PROTOCOLS (x: 2.74 .. 5.00)
# =========================================================================
draw_group(2.74, 0.55, 2.26, 5.45, '2. Partial Protocols')

draw_box(2.88, 4.58, 1.98, 0.90,
         'Single-View Occlusion',
         'Orthographic z-buffer\n' + r'$n \in \{256,\,512\}$')
draw_box(2.88, 3.35, 1.98, 0.90,
         'Full-Surface Sparse',
         'Uniform surface sample\n' + r'$n \in \{256,\,512\}$')
draw_box(2.88, 2.12, 1.98, 0.90,
         'Patch Removal',
         'Localized cavity voids\n10%, 25%, 40%')
draw_box(2.88, 0.80, 1.98, 0.98,
         'Stress Probes',
         'Sweep ' + r'$n \in [128,768]$' + '\nNoise ' + r'$\sigma \leq 0.01$' + ', 6 views')

# Connector Stage 1 -> Stage 2
ax.plot([2.27, 2.56], [1.29, 1.29], color='#000000', lw=1.15, zorder=6)
ax.plot([2.56, 2.56], [1.29, 5.03], color='#000000', lw=1.15, zorder=6)
for y_t in [5.03, 3.80, 2.57, 1.29]:
    draw_ortho_arrow([(2.56, y_t), (2.86, y_t)])

# =========================================================================
# STAGE 3: COMPLETION MODELS & CONTROLS (x: 5.36 .. 8.05)
# =========================================================================
draw_group(5.36, 0.55, 2.69, 5.45, '3. Models & Controls')

# Top: Routed Branch A
draw_box(5.52, 4.38, 2.37, 1.12,
         'Branch A: PointNet',
         'Fixed-slot MLP (9.62M)\nControls: PN-Var, sup-768')
# Middle: Routed Branch B (GeoTransformer)
draw_box(5.52, 2.76, 2.37, 1.22,
         'Branch B: GeoTransformer',
         'Anchored residual (1.14M)\nControls: FPS & 6 ablations')
# Bottom: External unrouted control (PCN-Lite)
draw_box(5.52, 0.80, 2.37, 1.12,
         'External Control: PCN-Lite',
         'Grid folding (1.39M, unrouted)\nFixed-512 & PCN-Lite-Var', fill='#F7F7F7')

# Connector Stage 2 -> Stage 3
ax.plot([4.88, 5.18], [5.03, 5.03], color='#000000', lw=1.15, zorder=6)
ax.plot([4.88, 5.18], [3.80, 3.80], color='#000000', lw=1.15, zorder=6)
ax.plot([4.88, 5.18], [2.57, 2.57], color='#000000', lw=1.15, zorder=6)
ax.plot([4.88, 5.18], [1.29, 1.29], color='#000000', lw=1.15, zorder=6)
ax.plot([5.18, 5.18], [1.29, 5.03], color='#000000', lw=1.15, zorder=6)
for y_m in [4.94, 3.37, 1.36]:
    draw_ortho_arrow([(5.18, y_m), (5.50, y_m)])

# =========================================================================
# STAGE 4: CARDINALITY-CONDITIONED ROUTING (x: 8.42 .. 10.58)
# =========================================================================
draw_group(8.42, 1.75, 2.16, 4.25, '4. Density Router')

draw_diamond(9.50, 3.92, 0.86, 0.66, 'Density\n' + r'$n < n_{\min}$' + ' ?')

draw_box(8.62, 4.92, 1.76, 0.68,
         'Dense Regime',
         'Select PointNet', fill='#F2F2F2', title_fs=8.0, sub_fs=7.2)

draw_box(8.62, 2.15, 1.76, 0.68,
         'Sparse Regime',
         'Select GeoTrans.', fill='#F2F2F2', title_fs=8.0, sub_fs=7.2)

# Validation calibration box below router group
draw_box(8.56, 0.80, 1.88, 0.68,
         'Val Calibration',
         r'$\hat{m}_n$' + ' via val CD-L1', title_fs=8.0, sub_fs=7.2)

# Connectors: ONLY PointNet & GeoTransformer -> Router Diamond
ax.plot([7.91, 8.22], [4.94, 4.94], color='#000000', lw=1.15, zorder=6)
ax.plot([7.91, 8.22], [3.37, 3.37], color='#000000', lw=1.15, zorder=6)
ax.plot([8.22, 8.22], [3.37, 4.94], color='#000000', lw=1.15, zorder=6)
draw_ortho_arrow([(8.22, 3.92), (8.62, 3.92)])

# Decision outputs
draw_ortho_arrow([(9.50, 4.58), (9.50, 4.90)], label='No', label_pos=(9.72, 4.68))
draw_ortho_arrow([(9.50, 3.26), (9.50, 2.85)], label='Yes', label_pos=(9.75, 2.98))
# Dashed calibration arrow -> right vertex of diamond
draw_ortho_arrow([(10.44, 1.14), (10.50, 1.14), (10.50, 3.92), (10.37, 3.92)], ls='--')

# =========================================================================
# STAGE 5: MULTI-AXIS EVALUATION & THEORY (x: 10.94 .. 13.05)
# =========================================================================
draw_group(10.94, 0.55, 2.11, 5.45, '5. Audit & Theory')

draw_box(11.08, 4.58, 1.83, 0.90,
         'Geometry Metrics',
         'CD-L1, F-Score@' + r'$\tau$' + '\nMean & P95 Mesh')
draw_box(11.08, 3.35, 1.83, 0.90,
         'Statistical Audit',
         'Cluster bootstrap\n3-seed & split checks')
draw_box(11.08, 2.12, 1.83, 0.90,
         'CPU Efficiency',
         'Unified-CPU ms\nParams & FLOPs')
draw_box(11.08, 0.80, 1.83, 0.98,
         'Error Analysis',
         'Slot-supervision &\nresidual bounds')

# Connectors Stage 4 -> Stage 5
ax.plot([10.40, 10.74], [5.26, 5.26], color='#000000', lw=1.15, zorder=6)
ax.plot([10.40, 10.74], [2.49, 2.49], color='#000000', lw=1.15, zorder=6)
ax.plot([10.74, 10.74], [1.29, 5.26], color='#000000', lw=1.15, zorder=6)
for y_e in [5.03, 3.80, 2.57, 1.29]:
    draw_ortho_arrow([(10.74, y_e), (11.06, y_e)])

# Unrouted bypass for PCN-Lite directly to Stage 5 bus (dashed-dot / bottom corridor)
ax.plot([7.91, 8.22], [1.36, 1.36], color='#000000', lw=1.05, ls=':', zorder=6)
ax.plot([8.22, 8.22], [0.42, 1.36], color='#000000', lw=1.05, ls=':', zorder=6)
ax.plot([8.22, 10.74], [0.42, 0.42], color='#000000', lw=1.05, ls=':', zorder=6)
draw_ortho_arrow([(10.74, 0.42), (10.74, 1.29)], lw=1.05, ls=':',
                 label='PCN-Lite bypass (unrouted control)', label_pos=(9.48, 0.44), label_va='bottom')

# Bottom legend
ax.plot([0.15, 13.05], [0.24, 0.24], color='#CCCCCC', lw=0.7)
ax.text(0.20, 0.10,
        'Legend:  Solid arrows = routed model flow (PointNet & GeoTransformer only);   Dotted arrow = unrouted PCN-Lite control bypass;   Dashed arrow = validation calibration.',
        fontsize=7.3, color='#222222', va='center', ha='left')

plt.tight_layout(pad=0.18)
for ext in ('png', 'pdf'):
    out_path = OUT_DIR / f'fig01_framework.{ext}'
    fig.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='#FFFFFF')
    print(f'Saved: {out_path}')
plt.close(fig)
