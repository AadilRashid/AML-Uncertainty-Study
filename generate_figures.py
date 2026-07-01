"""
generate_paper2_figures.py
Generates three publication-quality figures for Paper 2.
Figure 1: Slope graph showing rank reversal + dot plot of actual values
Figure 2: Cell-type x backbone uncertainty heatmap
Figure 3: 6-panel UMAP comparison
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches

BASE = r'f:\research\quickResearch\FuzzySystems\AML_LMU_UncertaintyStudy\results'
PATHS = {
    'resnet50': os.path.join(BASE, 'resnet50', 'extracted', 'aml_resnet50_20260630_0943'),
    'virchow2': os.path.join(BASE, 'virchow2', 'extracted', 'aml_virchow2_20260630_1000'),
    'dinov2':   os.path.join(BASE, 'dinov2',   'extracted', 'aml_dinov2_20260630_1805'),
}
OUT = r'f:\research\quickResearch\FuzzySystems\AML_LMU_UncertaintyStudy\figures'
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family':       'sans-serif',
    'font.size':         11,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':         False,
    'figure.dpi':        150,
    'savefig.dpi':       300,
    'savefig.bbox':      'tight',
    'savefig.facecolor': 'white',
})

BACKBONE_COLORS  = {'ResNet50': '#4A90D9', 'DINOv2': '#E05C5C', 'Virchow2': '#2E7D32'}
BACKBONE_MARKERS = {'ResNet50': 'o',       'DINOv2': 's',       'Virchow2': 'D'}
BACKBONE_LABELS  = ['ResNet50', 'DINOv2', 'Virchow2']

CELL_META = [
    ('KSC', 'Smudge cell',          'artefact',     0),
    ('MYB', 'Myeloblast',           'granulocytic', 1),
    ('MOB', 'Monoblast',            'monocytic',    1),
    ('EBO', 'Erythroblast',         'erythroid',    2),
    ('PMB', 'Promyeloblast',        'granulocytic', 2),
    ('PMO', 'Promyelocyte',         'granulocytic', 3),
    ('MON', 'Monocyte',             'monocytic',    3),
    ('MYO', 'Myelocyte',            'granulocytic', 4),
    ('MMZ', 'Metamyelocyte',        'granulocytic', 5),
    ('NGB', 'Band neutrophil',      'granulocytic', 6),
    ('LYA', 'Atypical lymphocyte',  'lymphoid',     6),
    ('BAS', 'Basophil',             'basophilic',   7),
    ('LYT', 'Lymphocyte',           'lymphoid',     7),
    ('EOS', 'Eosinophil',           'eosinophilic', 7),
    ('NGS', 'Segmented neutrophil', 'granulocytic', 7),
]
LINEAGE_COLORS = {
    'granulocytic': '#1565C0', 'monocytic':    '#E05C5C',
    'erythroid':    '#C62828', 'lymphoid':     '#6A1B9A',
    'eosinophilic': '#2E7D32', 'basophilic':   '#F57F17',
    'artefact':     '#9E9E9E',
}

def load_results(bk):
    p = PATHS[bk]
    with open(os.path.join(p, 'eval_results.json')) as f:
        ev = json.load(f)
    with open(os.path.join(p, 'statistical_tests.json')) as f:
        st = json.load(f)
    df_unc     = pd.read_csv(os.path.join(p, 'uncertainty_per_celltype.csv'))
    umap       = np.load(os.path.join(p, 'umap_coords.npy'))
    labels_sub = np.load(os.path.join(p, 'labels_sub.npy'))
    hard_labels= np.load(os.path.join(p, 'hard_labels.npy'))
    return ev, st, df_unc, umap, labels_sub, hard_labels

print('Loading data...')
data = {k: load_results(k) for k in PATHS}
print('Done.')

# ── FIGURE 1: Slope graph + dot plot ─────────────────────────────────────────
print('Generating Figure 1...')

mt = {}
for bk, label in [('resnet50','ResNet50'),('dinov2','DINOv2'),('virchow2','Virchow2')]:
    ev = data[bk][0]
    mt[label] = {
        'Silhouette': ev['results_optimal_c']['silhouette'],
        'DBI':        ev['results_optimal_c']['dbi'],
        'CHS':        ev['results_optimal_c']['chs'],
        'ARI':        ev['results_c15']['ari'],
        'NMI':        ev['results_c15']['nmi'],
    }

fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                          gridspec_kw={'width_ratios': [1.3, 1]})
fig.patch.set_facecolor('white')

# Left: slope graph
ax = axes[0]
ax.set_facecolor('white')

# Ranks: internal (Silhouette, higher=better)
# DINOv2=1st, ResNet50=2nd, Virchow2=3rd
y_int = {'DINOv2': 3, 'ResNet50': 2, 'Virchow2': 1}
# Ranks: external (ARI, higher=better)
# Virchow2=1st, ResNet50=2nd, DINOv2=3rd
y_ext = {'Virchow2': 3, 'ResNet50': 2, 'DINOv2': 1}

for b in BACKBONE_LABELS:
    yi, ye = y_int[b], y_ext[b]
    ax.plot([0, 1], [yi, ye], color=BACKBONE_COLORS[b],
            lw=2.8, alpha=0.85, zorder=2, solid_capstyle='round')
    ax.scatter(0, yi, color=BACKBONE_COLORS[b], s=130, zorder=3,
               marker=BACKBONE_MARKERS[b], linewidths=0)
    ax.scatter(1, ye, color=BACKBONE_COLORS[b], s=130, zorder=3,
               marker=BACKBONE_MARKERS[b], linewidths=0)
    ss  = mt[b]['Silhouette']
    ari = mt[b]['ARI']
    ax.text(-0.07, yi, f'{b}\nSS={ss:.3f}',
            ha='right', va='center', fontsize=9.5,
            color=BACKBONE_COLORS[b], fontweight='bold')
    ax.text(1.07, ye, f'{b}\nARI={ari:.3f}',
            ha='left', va='center', fontsize=9.5,
            color=BACKBONE_COLORS[b], fontweight='bold')

ax.text(0,   3.65, 'Internal\nMetrics',  ha='center', va='bottom',
        fontsize=11, fontweight='bold', color='#333333')
ax.text(1,   3.65, 'External\nMetrics',  ha='center', va='bottom',
        fontsize=11, fontweight='bold', color='#333333')
ax.text(0,   0.45, '(Silhouette, DBI, CHS)', ha='center', va='top',
        fontsize=8,  color='#999999', style='italic')
ax.text(1,   0.45, '(ARI, NMI vs 15 labels)', ha='center', va='top',
        fontsize=8,  color='#999999', style='italic')
for rank, lbl in [(3,'Best'), (2,''), (1,'Worst')]:
    ax.text(-0.38, rank, lbl, ha='center', va='center',
            fontsize=8, color='#BBBBBB')
ax.axvline(0, color='#DDDDDD', lw=1.5, zorder=1)
ax.axvline(1, color='#DDDDDD', lw=1.5, zorder=1)
ax.set_xlim(-0.55, 1.55)
ax.set_ylim(0.3, 4.1)
ax.axis('off')
ax.set_title('Rank Reversal: Internal vs External Metrics',
             fontsize=12, fontweight='bold', pad=18)
ax.annotate('', xy=(0.82, 1.2), xytext=(0.18, 2.8),
            arrowprops=dict(arrowstyle='<->', color='#999999',
                            lw=1.5, mutation_scale=12))
ax.text(0.5, 2.0, 'Ranking\nreverses', ha='center', va='center',
        fontsize=8.5, color='#666666', style='italic',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                  edgecolor='#CCCCCC', alpha=0.9))

# Right: dot plot of actual values
ax2 = axes[1]
ax2.set_facecolor('#FAFAFA')
ax2.spines[['top','right','left']].set_visible(False)
ax2.tick_params(left=False)

rows = [('ARI (c=15)', 'ARI'), ('NMI (c=15)', 'NMI'), ('Silhouette', 'Silhouette')]
for i, (label, key) in enumerate(rows):
    vals = {b: mt[b][key] for b in BACKBONE_LABELS}
    xmin, xmax = min(vals.values()), max(vals.values())
    ax2.hlines(i, xmin, xmax, colors='#DDDDDD', lw=2, zorder=1)
    for b in BACKBONE_LABELS:
        ax2.scatter(vals[b], i, color=BACKBONE_COLORS[b],
                    marker=BACKBONE_MARKERS[b], s=110, zorder=3, linewidths=0)
    # stagger labels to avoid overlap
    offsets = {'ResNet50': -0.055, 'DINOv2': 0.055, 'Virchow2': 0.0}
    vas     = {'ResNet50': 'top',  'DINOv2': 'bottom', 'Virchow2': 'bottom'}
    for b in BACKBONE_LABELS:
        ax2.text(vals[b], i + offsets[b] * 5, f'{vals[b]:.3f}',
                 ha='center', va=vas[b], fontsize=8.5,
                 color=BACKBONE_COLORS[b])

ax2.set_yticks(range(len(rows)))
ax2.set_yticklabels([r[0] for r in rows], fontsize=10)
ax2.set_xlabel('Value', fontsize=10)
ax2.set_title('Metric Values', fontsize=12, fontweight='bold', pad=18)
ax2.xaxis.grid(True, linestyle='--', alpha=0.4, color='#CCCCCC')
ax2.set_axisbelow(True)
ax2.set_xlim(left=0)

legend_els = [
    Line2D([0],[0], marker=BACKBONE_MARKERS[b], color='w',
           markerfacecolor=BACKBONE_COLORS[b], markersize=9, label=b)
    for b in BACKBONE_LABELS
]
fig.legend(handles=legend_els, loc='lower center', ncol=3,
           fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.suptitle('Internal Clustering Metrics and Biological Alignment\n'
             'are Dissociated Across Backbone Families',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
fig1_path = os.path.join(OUT, 'figure1_dissociation_dotplot.png')
plt.savefig(fig1_path)
print(f'  Saved: {fig1_path}')
plt.close()

# ── FIGURE 2: Uncertainty heatmap ─────────────────────────────────────────────
print('Generating Figure 2...')

abbr_order    = [c[0] for c in CELL_META]
label_order   = [f"{c[0]}\n{c[1]}" for c in CELL_META]
lineage_order = [c[2] for c in CELL_META]

omega_matrix = np.zeros((len(abbr_order), 3))
bk_keys = ['resnet50', 'dinov2', 'virchow2']
for col, bk in enumerate(bk_keys):
    df = data[bk][2].set_index('abbr')
    for row, abbr in enumerate(abbr_order):
        if abbr in df.index:
            omega_matrix[row, col] = df.loc[abbr, 'mean_omega']

fig, ax = plt.subplots(figsize=(7, 9))
fig.patch.set_facecolor('white')
cmap = mcolors.LinearSegmentedColormap.from_list(
    'omega', ['#1565C0', '#E3F2FD', '#FFEBEE', '#C62828'], N=256)
im = ax.imshow(omega_matrix, cmap=cmap, aspect='auto', vmin=0.20, vmax=0.65)

ax.set_xticks([0, 1, 2])
ax.set_xticklabels(['ResNet50', 'DINOv2', 'Virchow2'],
                   fontsize=12, fontweight='bold')
ax.set_yticks(range(len(abbr_order)))
ax.set_yticklabels(label_order, fontsize=9)
ax.tick_params(axis='x', bottom=False, top=True,
               labelbottom=False, labeltop=True)

for i in range(len(abbr_order)):
    for j in range(3):
        val = omega_matrix[i, j]
        tc = 'white' if (val > 0.52 or val < 0.28) else '#333333'
        ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                fontsize=8.5, fontweight='bold', color=tc)

for i, lineage in enumerate(lineage_order):
    ax.add_patch(mpatches.Rectangle(
        (-0.48, i - 0.5), 0.08, 1.0,
        color=LINEAGE_COLORS.get(lineage, '#9E9E9E'),
        transform=ax.transData, clip_on=False, zorder=5))

for i, c in enumerate(CELL_META):
    if c[3] > 0:
        ax.text(3.35, i, f'S{c[3]}', ha='left', va='center',
                fontsize=8, color='#666666', transform=ax.transData)

cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.12)
cbar.set_label('Mean Unified Uncertainty $\\Omega$', fontsize=10)
cbar.ax.tick_params(labelsize=9)

lineage_patches = [
    mpatches.Patch(color=LINEAGE_COLORS[l], label=l.capitalize())
    for l in ['granulocytic','monocytic','lymphoid',
              'erythroid','eosinophilic','basophilic','artefact']
]
ax.legend(handles=lineage_patches, loc='lower left',
          bbox_to_anchor=(0, -0.18), ncol=4, fontsize=8,
          frameon=False, title='Lineage', title_fontsize=9)

ax.set_title('Cell-Type Uncertainty by Backbone\n'
             'Virchow2 shows strongly structured, cell-type-specific $\\Omega$',
             fontsize=12, fontweight='bold', pad=20)

for spine_pos in [2.5, -0.5]:
    ax.axvline(spine_pos, color='#2E7D32', lw=2.5, alpha=0.4)

plt.tight_layout()
fig2_path = os.path.join(OUT, 'figure2_uncertainty_heatmap.png')
plt.savefig(fig2_path)
print(f'  Saved: {fig2_path}')
plt.close()

# ── FIGURE 3: 6-panel UMAP ────────────────────────────────────────────────────
print('Generating Figure 3...')

N_CLASSES  = 15
CELL_CMAP  = plt.colormaps['tab20'].resampled(N_CLASSES)
CELL_COLORS= {i: CELL_CMAP(i) for i in range(N_CLASSES)}
idx_to_abbr= {i: CELL_META[i][0] for i in range(N_CLASSES)}

fig, axes = plt.subplots(3, 2, figsize=(12, 15))
fig.patch.set_facecolor('white')

bk_display = ['ResNet50', 'DINOv2', 'Virchow2']
bk_keys2   = ['resnet50', 'dinov2', 'virchow2']

for row, (bk, bk_label) in enumerate(zip(bk_keys2, bk_display)):
    ev, st, df_unc, umap, labels_sub, hard_labels = data[bk]
    n_clusters = int(hard_labels.max()) + 1

    ax_gt = axes[row, 0]
    ax_gt.set_facecolor('#F8F8F8')
    for cls_idx in range(N_CLASSES):
        mask = labels_sub == cls_idx
        if mask.sum() == 0: continue
        ax_gt.scatter(umap[mask,0], umap[mask,1],
                      c=[CELL_COLORS[cls_idx]], s=6, alpha=0.5,
                      edgecolors='none', rasterized=True)
    ax_gt.set_title(f'{bk_label} — Ground Truth\n(15 cell types)',
                    fontsize=11, fontweight='bold')
    ax_gt.set_xlabel('UMAP 1', fontsize=9)
    ax_gt.set_ylabel('UMAP 2', fontsize=9)
    ax_gt.tick_params(labelsize=8)
    ax_gt.spines[['left','bottom']].set_color('#CCCCCC')

    ax_cl = axes[row, 1]
    ax_cl.set_facecolor('#F8F8F8')
    cluster_cmap = plt.colormaps['Set2'].resampled(n_clusters)
    for c in range(n_clusters):
        mask = hard_labels == c
        ax_cl.scatter(umap[mask,0], umap[mask,1],
                      c=[cluster_cmap(c)], s=6, alpha=0.5,
                      edgecolors='none', rasterized=True)
    ari_val = ev['results_c15']['ari']
    ss_val  = ev['results_optimal_c']['silhouette']
    ax_cl.set_title(f'{bk_label} — Predicted Clusters (c={n_clusters})\n'
                    f'ARI={ari_val:.3f}  SS={ss_val:.3f}',
                    fontsize=11, fontweight='bold')
    ax_cl.set_xlabel('UMAP 1', fontsize=9)
    ax_cl.set_ylabel('UMAP 2', fontsize=9)
    ax_cl.tick_params(labelsize=8)
    ax_cl.spines[['left','bottom']].set_color('#CCCCCC')

legend_els_gt = [
    Line2D([0],[0], marker='o', color='w',
           markerfacecolor=CELL_COLORS[i], markersize=7,
           label=idx_to_abbr[i])
    for i in range(N_CLASSES)
]
fig.legend(handles=legend_els_gt, loc='lower center', ncol=8,
           fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02),
           title='Ground-truth cell types', title_fontsize=9)
fig.suptitle('UMAP Embeddings: Ground Truth vs Predicted Clusters\n'
             'Virchow2 shows partial monocytic/myeloid lineage recovery',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
fig3_path = os.path.join(OUT, 'figure3_umap_comparison.png')
plt.savefig(fig3_path)
print(f'  Saved: {fig3_path}')
plt.close()

print('\nAll figures generated:')
for fp in [fig1_path, fig2_path, fig3_path]:
    print(f'  {os.path.basename(fp)}  ({os.path.getsize(fp)//1024} KB)')
