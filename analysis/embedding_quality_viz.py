import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch

base = '/home/juke/git/AI-CoScientist/data'
mbbn = None
for d in os.listdir(base):
    if 'enigma' in d:
        mbbn = os.path.join(base, d, 'MBBN')
        outdir = os.path.join(base, d)
        break
os.chdir(mbbn)

with open('ic_loss_analysis.json') as f:
    data = json.load(f)
with open('ic_loss_stat_validation.json') as f:
    stat = json.load(f)

def F(v):
    return float(v) if isinstance(v, str) else v

cfgs = ['No IC Loss', 'IC lambda=0.01', 'IC lambda=0.05', 'IC lambda=0.10']
clrs = ['#607D8B', '#4CAF50', '#FF9800', '#F44336']
labs = ['Baseline ($\\lambda$=0)', '$\\lambda$=0.01', '$\\lambda$=0.05', '$\\lambda$=0.10']

fig = plt.figure(figsize=(20, 22))
gs = GridSpec(4, 2, figure=fig, hspace=0.35, wspace=0.30,
              left=0.08, right=0.95, top=0.93, bottom=0.04)

fig.suptitle('Embedding Quality Analysis: 4 Metrics Explained & Visualized',
             fontsize=18, fontweight='bold', y=0.97)

# ====================================================================
# Panel A: Schematic diagram explaining the 4 metrics
# ====================================================================
ax = fig.add_subplot(gs[0, 0])
ax.set_xlim(0, 10); ax.set_ylim(0, 10)
ax.set_aspect('equal')
ax.axis('off')
ax.set_title('(a) What We Measure in Embedding Space', fontweight='bold', fontsize=12)

# Draw subject clusters
from matplotlib.patches import Circle, FancyArrowPatch
import matplotlib.patches as mpatches

# Subject A (control) - 3 windows
for i, (x, y) in enumerate([(2.5, 7.5), (3.0, 8.2), (2.2, 8.0)]):
    c = Circle((x, y), 0.2, color='#2196F3', alpha=0.7)
    ax.add_patch(c)
    if i == 0: ax.text(x, y, 'A', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
ax.text(2.5, 6.8, 'Subj A (Ctrl)', ha='center', fontsize=8, color='#2196F3')

# Subject B (control) - 3 windows
for i, (x, y) in enumerate([(5.0, 7.0), (5.3, 7.7), (4.7, 7.4)]):
    c = Circle((x, y), 0.2, color='#2196F3', alpha=0.7)
    ax.add_patch(c)
    if i == 0: ax.text(x, y, 'B', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
ax.text(5.0, 6.3, 'Subj B (Ctrl)', ha='center', fontsize=8, color='#2196F3')

# Subject C (patient) - 3 windows
for i, (x, y) in enumerate([(7.5, 3.0), (7.8, 3.7), (7.2, 3.4)]):
    c = Circle((x, y), 0.2, color='#F44336', alpha=0.7)
    ax.add_patch(c)
    if i == 0: ax.text(x, y, 'C', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
ax.text(7.5, 2.3, 'Subj C (Patient)', ha='center', fontsize=8, color='#F44336')

# Subject D (patient) - 3 windows
for i, (x, y) in enumerate([(4.5, 2.5), (4.8, 3.2), (4.2, 2.9)]):
    c = Circle((x, y), 0.2, color='#F44336', alpha=0.7)
    ax.add_patch(c)
    if i == 0: ax.text(x, y, 'D', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
ax.text(4.5, 1.8, 'Subj D (Patient)', ha='center', fontsize=8, color='#F44336')

# Arrows for within-subject distance
ax.annotate('', xy=(3.0, 8.2), xytext=(2.2, 8.0),
            arrowprops=dict(arrowstyle='<->', color='green', lw=1.5))
ax.text(1.2, 8.8, 'Within-Subj\nDistance', fontsize=7, color='green', fontweight='bold')

# Arrow for between-subject distance
ax.annotate('', xy=(5.0, 7.0), xytext=(2.5, 7.5),
            arrowprops=dict(arrowstyle='<->', color='purple', lw=1.5, ls='--'))
ax.text(3.2, 6.0, 'Between-Subj\nDistance', fontsize=7, color='purple', fontweight='bold')

# Centroids
ctrl_cx, ctrl_cy = 3.75, 7.5
ptnt_cx, ptnt_cy = 6.0, 3.0
ax.plot(ctrl_cx, ctrl_cy, '*', ms=15, color='#2196F3', markeredgecolor='black', zorder=10)
ax.plot(ptnt_cx, ptnt_cy, '*', ms=15, color='#F44336', markeredgecolor='black', zorder=10)
ax.annotate('', xy=(ptnt_cx, ptnt_cy), xytext=(ctrl_cx, ctrl_cy),
            arrowprops=dict(arrowstyle='<->', color='black', lw=2.5))
ax.text(5.5, 5.5, 'Class Centroid\nDistance', fontsize=8, color='black', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))

# Legend box
legend_text = ("4 Metrics:\n"
               "1. Within-Subj Dist (green)\n"
               "   Same person, diff windows\n"
               "2. Between-Subj Dist (purple)\n"
               "   Different people\n"
               "3. FP Ratio = Between/Within\n"
               "   Subject identity strength\n"
               "4. Class Centroid Dist (black)\n"
               "   Ctrl vs Patient separation")
ax.text(0.1, 0.3, legend_text, fontsize=7, fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))

# ====================================================================
# Panel B: How IC loss changes the embedding space
# ====================================================================
ax = fig.add_subplot(gs[0, 1])
ax.set_xlim(0, 10); ax.set_ylim(0, 10)
ax.set_aspect('equal')
ax.axis('off')
ax.set_title('(b) IC Loss Effect on Embedding Space', fontweight='bold', fontsize=12)

# Before IC (left half): scattered
ax.text(2.5, 9.5, 'Without IC Loss', fontsize=10, ha='center', fontweight='bold', color='gray')
np.random.seed(42)
for _ in range(6):
    x, y = np.random.uniform(0.5, 4.5), np.random.uniform(2, 8)
    col = '#2196F3' if y > 5 else '#F44336'
    c = Circle((x, y), 0.18, color=col, alpha=0.5)
    ax.add_patch(c)

# After IC (right half): clustered
ax.text(7.5, 9.5, 'With IC Loss', fontsize=10, ha='center', fontweight='bold', color='black')
# Control cluster (tight)
for dx, dy in [(-0.2, 0.1), (0.15, -0.15), (0.0, 0.2), (-0.1, -0.1), (0.2, 0.05), (-0.15, 0.15)]:
    c = Circle((6.8+dx, 7.5+dy), 0.15, color='#2196F3', alpha=0.7)
    ax.add_patch(c)
# Patient cluster (tight)
for dx, dy in [(-0.2, 0.1), (0.15, -0.15), (0.0, 0.2), (-0.1, -0.1), (0.2, 0.05), (-0.15, 0.15)]:
    c = Circle((8.2+dx, 3.5+dy), 0.15, color='#F44336', alpha=0.7)
    ax.add_patch(c)

# Arrow showing IC effect
ax.annotate('', xy=(5.5, 5), xytext=(4.8, 5),
            arrowprops=dict(arrowstyle='->', color='black', lw=3))
ax.text(5.15, 5.5, 'IC\nLoss', ha='center', fontsize=9, fontweight='bold')

# Key effect annotations
ax.text(7.5, 1.5, 'IC Loss pulls same-subject\nwindows together & pushes\ndifferent subjects apart.\nClass separation emerges\nas a byproduct.',
        fontsize=8, ha='center', fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#E8F5E9', alpha=0.8))

# Dividing line
ax.plot([5, 5], [0.5, 9], color='gray', ls=':', lw=1, alpha=0.5)

# ====================================================================
# Panel C: Within-Subject Distance Evolution
# ====================================================================
ax = fig.add_subplot(gs[1, 0])
for i, c in enumerate(cfgs):
    ep = [m['epoch'] for m in data[c]['emb_metrics']]
    wi = [F(m['within_mean']) for m in data[c]['emb_metrics']]
    ax.plot(ep, wi, 'o-', color=clrs[i], lw=2.5, ms=6, label=labs[i])
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Mean L2 Distance', fontsize=11)
ax.set_title('(c) Within-Subject Distance Over Training\n'
             'Same person, different time windows', fontweight='bold', fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2)
ax.text(12, 0.05, 'Higher IC $\\lambda$ = same-subject\nembeddings more spread out\n(but still tighter than between-subj)',
        fontsize=8, style='italic', color='gray')

# ====================================================================
# Panel D: Between-Subject Distance Evolution
# ====================================================================
ax = fig.add_subplot(gs[1, 1])
for i, c in enumerate(cfgs):
    ep = [m['epoch'] for m in data[c]['emb_metrics']]
    bt = [F(m['between_mean']) for m in data[c]['emb_metrics']]
    ax.plot(ep, bt, 'o-', color=clrs[i], lw=2.5, ms=6, label=labs[i])
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Mean L2 Distance', fontsize=11)
ax.set_title('(d) Between-Subject Distance Over Training\n'
             'Different people', fontweight='bold', fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2)

# Annotate peak at epoch 10
ax.annotate('Peak expansion\nat epoch 10',
            xy=(10, F(data['IC lambda=0.10']['emb_metrics'][2]['between_mean'])),
            xytext=(15, 1.05),
            fontsize=9, fontweight='bold', color=clrs[3],
            arrowprops=dict(arrowstyle='->', color=clrs[3], lw=1.5))

# ====================================================================
# Panel E: Fingerprint Ratio Evolution
# ====================================================================
ax = fig.add_subplot(gs[2, 0])
for i, c in enumerate(cfgs):
    ep = [m['epoch'] for m in data[c]['emb_metrics']]
    fp = [F(m['fingerprint_ratio']) for m in data[c]['emb_metrics']]
    ax.plot(ep, fp, 'o-', color=clrs[i], lw=2.5, ms=6, label=labs[i])
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Between / Within Ratio', fontsize=11)
ax.set_title('(e) Fingerprint Ratio = Between-Dist / Within-Dist\n'
             'Higher = stronger subject identity', fontweight='bold', fontsize=11)
ax.legend(fontsize=9)
ax.axhline(1.0, color='gray', ls='--', alpha=0.5, lw=1)
ax.text(20, 1.03, 'ratio=1: no identity signal', fontsize=8, color='gray')
ax.grid(True, alpha=0.2)

# ====================================================================
# Panel F: Class Centroid Distance Evolution
# ====================================================================
ax = fig.add_subplot(gs[2, 1])
for i, c in enumerate(cfgs):
    ep = [m['epoch'] for m in data[c]['emb_metrics']]
    cd = [F(m['class_centroid_dist']) for m in data[c]['emb_metrics']]
    ax.plot(ep, cd, 'o-', color=clrs[i], lw=2.5, ms=6, label=labs[i])
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('L2 Distance (Ctrl centroid - Patient centroid)', fontsize=11)
ax.set_title('(f) Class Centroid Distance Over Training\n'
             'Higher = better diagnosis separation', fontweight='bold', fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2)

# Final values annotation
for i, c in enumerate(cfgs):
    final_cd = F(data[c]['emb_metrics'][-1]['class_centroid_dist'])
    ax.text(25, final_cd, '  %.3f' % final_cd, fontsize=8, color=clrs[i], fontweight='bold', va='center')

# ====================================================================
# Panel G: 5-seed statistical comparison (bar chart with individual points)
# ====================================================================
ax = fig.add_subplot(gs[3, 0])
stat_cfgs = ['baseline', 'lam_0.01', 'lam_0.05', 'lam_0.10']
stat_labs = ['Baseline', '$\\lambda$=0.01', '$\\lambda$=0.05', '$\\lambda$=0.10']
stat_clrs = clrs

x = np.arange(4)
cd_means = [F(stat['desc_stats'][c]['class_dist']['mean']) for c in stat_cfgs]
cd_stds = [F(stat['desc_stats'][c]['class_dist']['std']) for c in stat_cfgs]

bars = ax.bar(x, cd_means, yerr=cd_stds, capsize=6, color=stat_clrs, alpha=0.7,
              edgecolor='black', lw=0.5)

# Overlay individual seed points
for i, c in enumerate(stat_cfgs):
    vals = [F(v) for v in stat['desc_stats'][c]['class_dist']['values']]
    jitter = np.random.uniform(-0.15, 0.15, len(vals))
    ax.scatter(np.full(len(vals), i) + jitter, vals, color='black', s=25, zorder=5, alpha=0.7)

# p-value annotations
pvals = ['', 'p=0.001***', 'p<0.001***', 'p<0.001***']
for i in range(1, 4):
    pct = (cd_means[i] - cd_means[0]) / cd_means[0] * 100
    ax.text(i, cd_means[i] + cd_stds[i] + 0.02,
            '%s\n+%.1f%%' % (pvals[i], pct),
            ha='center', fontsize=7.5, fontweight='bold', color=stat_clrs[i])

ax.set_xticks(x)
ax.set_xticklabels(stat_labs, fontsize=9)
ax.set_ylabel('Class Centroid Distance', fontsize=11)
ax.set_title('(g) Statistical Validation: Class Separation\n'
             '5 seeds, paired t-test vs baseline', fontweight='bold', fontsize=11)
ax.set_ylim(0, 0.85)
ax.grid(True, alpha=0.1, axis='y')

# ====================================================================
# Panel H: Effect size (Cohen's d) summary
# ====================================================================
ax = fig.add_subplot(gs[3, 1])

metrics = ['Class Centroid\nDistance', 'Fingerprint\nRatio', 'Val\nAccuracy', 'Overfit\nGap']
# Cohen's d values from the stat experiment
d_vals = {
    '$\\lambda$=0.01': [4.46, -0.08, 0.24, -0.50],
    '$\\lambda$=0.05': [7.03, 0.50, -0.00, -0.37],
    '$\\lambda$=0.10': [5.36, 1.89, -0.77, -0.36],
}

x = np.arange(len(metrics))
w = 0.25
for i, (lbl, ds) in enumerate(d_vals.items()):
    offset = (i - 1) * w
    bars = ax.barh(x + offset, ds, w, color=clrs[i+1], alpha=0.85,
                   edgecolor='black', lw=0.3, label=lbl)

ax.axvline(0, color='black', lw=0.8)
ax.axvline(0.8, color='green', ls=':', alpha=0.5, lw=1)
ax.axvline(-0.8, color='red', ls=':', alpha=0.5, lw=1)
ax.text(0.85, -0.6, 'large\neffect', fontsize=7, color='green', alpha=0.6)
ax.text(-1.5, -0.6, 'large\nnegative', fontsize=7, color='red', alpha=0.6)

ax.set_yticks(x)
ax.set_yticklabels(metrics, fontsize=9)
ax.set_xlabel("Cohen's d (paired, vs baseline)", fontsize=11)
ax.set_title("(h) Effect Size Summary (Cohen's d)\n"
             "Positive = improvement over baseline", fontweight='bold', fontsize=11)
ax.legend(fontsize=8, loc='upper right')
ax.set_xlim(-2, 8)
ax.grid(True, alpha=0.15, axis='x')

out = os.path.join(outdir, 'embedding_quality_analysis.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print("Saved:", out)
