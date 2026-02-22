import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit

base = '/home/juke/git/AI-CoScientist/data'
mbbn = None
for d in os.listdir(base):
    if 'enigma' in d:
        mbbn = os.path.join(base, d, 'MBBN')
        outdir = os.path.join(base, d)
        break
os.chdir(mbbn)

with open('ic_loss_stat_validation.json') as f:
    stat = json.load(f)

def F(v):
    return float(v) if isinstance(v, str) else v

# ===== DATA =====
n_subj = np.array([80, 200, 800])
val_base = np.array([0.667, 0.683, 0.787])
val_ic05 = np.array([0.646, 0.683, 0.792])
val_ic10 = np.array([0.646, 0.672, 0.787])
val_combo = np.array([0.583, 0.692, 0.804])

gap_base = np.array([0.208, 0.068, 0.037])
gap_ic05 = np.array([0.203, 0.062, 0.040])
gap_combo = np.array([0.255, 0.064, 0.048])

# stat validation (200-subj, 5-seed)
stat_val = {k: stat['desc_stats'][k]['best_val'] for k in ['baseline','lam_0.01','lam_0.05','lam_0.10']}
stat_gap = {k: stat['desc_stats'][k]['gap'] for k in ['baseline','lam_0.01','lam_0.05','lam_0.10']}
stat_cd = {k: stat['desc_stats'][k]['class_dist'] for k in ['baseline','lam_0.01','lam_0.05','lam_0.10']}
stat_fp = {k: stat['desc_stats'][k]['fp_ratio'] for k in ['baseline','lam_0.01','lam_0.05','lam_0.10']}

# Scaling model
def log_model(x, a, b):
    return a * np.log(x) + b

proj_x = np.linspace(80, 5000, 200)
enigma = {'MDD':1728, 'SZ':2028, 'ASD':1571, 'ADHD':1985, 'BD':1232}

fits = {}
for name, vals in [('Baseline', val_base), ('IC 0.05', val_ic05), ('IC 0.10', val_ic10), ('COMBO-IC', val_combo)]:
    p, _ = curve_fit(log_model, n_subj, vals)
    fits[name] = p

# ===== FIGURE =====
fig = plt.figure(figsize=(22, 28))
gs = GridSpec(5, 2, figure=fig, hspace=0.32, wspace=0.30,
              left=0.08, right=0.95, top=0.94, bottom=0.03)

fig.suptitle('Instance Contrastive (IC) Loss\nQuantitative Analysis & Real-Data Projection Report',
             fontsize=20, fontweight='bold', y=0.97)

clr_base = '#607D8B'
clr_01 = '#4CAF50'
clr_05 = '#FF9800'
clr_10 = '#F44336'
clr_combo = '#9C27B0'

# =============================================
# Panel 1: Scaling Law - Val Accuracy
# =============================================
ax = fig.add_subplot(gs[0, 0])
for name, vals, c, mk in [('Baseline', val_base, clr_base, 's'),
                            ('IC 0.05', val_ic05, clr_05, 'o'),
                            ('IC 0.10', val_ic10, clr_10, '^'),
                            ('COMBO-IC', val_combo, clr_combo, 'D')]:
    ax.scatter(n_subj, vals*100, color=c, s=80, zorder=5, marker=mk)
    proj_y = np.clip(log_model(proj_x, *fits[name]), 0.5, 0.95) * 100
    ax.plot(proj_x, proj_y, color=c, lw=2, ls='--' if 'IC' in name else '-', label=name, alpha=0.8)

for nm, n in enigma.items():
    ax.axvline(n, color='gray', alpha=0.15, lw=1)
    ax.text(n, 62, nm, ha='center', fontsize=6, color='gray', rotation=90)

ax.set_xlabel('N subjects', fontsize=11)
ax.set_ylabel('Val Accuracy (%)', fontsize=11)
ax.set_title('A. Scaling Law: acc = a ln(N) + b', fontweight='bold', fontsize=12)
ax.legend(fontsize=9, loc='lower right')
ax.set_xlim(0, 3500)
ax.set_ylim(55, 95)
ax.grid(True, alpha=0.2)
ax.fill_between([800, 3500], 55, 95, alpha=0.03, color='green')
ax.text(2100, 57, 'Projection Zone', fontsize=9, color='green', alpha=0.5, ha='center')

# =============================================
# Panel 2: Scaling Slope Comparison
# =============================================
ax = fig.add_subplot(gs[0, 1])
names = ['Baseline', 'IC 0.05', 'IC 0.10', 'COMBO-IC']
slopes = [fits[n][0] for n in names]
r2s = []
for name, vals in [('Baseline', val_base), ('IC 0.05', val_ic05), ('IC 0.10', val_ic10), ('COMBO-IC', val_combo)]:
    pred = log_model(n_subj, *fits[name])
    ss_res = np.sum((vals - pred)**2)
    ss_tot = np.sum((vals - vals.mean())**2)
    r2s.append(1 - ss_res/ss_tot)

colors_bar = [clr_base, clr_05, clr_10, clr_combo]
bars = ax.bar(range(4), slopes, color=colors_bar, alpha=0.85, edgecolor='black', lw=0.5)
for i, (s, r) in enumerate(zip(slopes, r2s)):
    ax.text(i, s + 0.001, 'a=%.3f\nR²=%.3f' % (s, r), ha='center', fontsize=8, fontweight='bold')
ax.set_xticks(range(4))
ax.set_xticklabels(['Baseline', '$\\lambda$=0.05', '$\\lambda$=0.10', 'COMBO-IC'], fontsize=9)
ax.set_ylabel('Scaling slope (a)', fontsize=11)
ax.set_title('B. Scaling Slope: IC > Baseline', fontweight='bold', fontsize=12)
ax.axhline(slopes[0], color=clr_base, ls='--', alpha=0.5)
ax.set_ylim(0, 0.11)

# =============================================
# Panel 3: Statistical Validation (200-subj, 5-seed)
# =============================================
ax = fig.add_subplot(gs[1, 0])
cfgs = ['baseline', 'lam_0.01', 'lam_0.05', 'lam_0.10']
cfg_labels = ['Baseline', '$\\lambda$=0.01', '$\\lambda$=0.05', '$\\lambda$=0.10']
cfg_colors = [clr_base, clr_01, clr_05, clr_10]

x = np.arange(4)
means = [stat_val[c]['mean']*100 for c in cfgs]
stds = [stat_val[c]['std']*100 for c in cfgs]
bars = ax.bar(x, means, yerr=stds, capsize=5, color=cfg_colors, alpha=0.85, edgecolor='black', lw=0.5)
for i, (m, s) in enumerate(zip(means, stds)):
    ax.text(i, m + s + 0.3, '%.1f%%' % m, ha='center', fontsize=9, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(cfg_labels, fontsize=9)
ax.set_ylabel('Val Accuracy (%)', fontsize=11)
ax.set_title('C. 200-Subject: 5-Seed Validation', fontweight='bold', fontsize=12)
ax.set_ylim(62, 76)
ax.axhline(means[0], color=clr_base, ls='--', alpha=0.4)

# =============================================
# Panel 4: Embedding Quality (Class Separation + FP Ratio)
# =============================================
ax = fig.add_subplot(gs[1, 1])
x = np.arange(4)
w = 0.35
cd_means = [F(stat_cd[c]['mean']) for c in cfgs]
cd_stds = [F(stat_cd[c]['std']) for c in cfgs]
fp_means = [F(stat_fp[c]['mean']) for c in cfgs]
fp_stds = [F(stat_fp[c]['std']) for c in cfgs]

ax2 = ax.twinx()
b1 = ax.bar(x - w/2, cd_means, w, yerr=cd_stds, capsize=4, color=cfg_colors, alpha=0.8, edgecolor='black', lw=0.5, label='Class Dist')
b2 = ax2.bar(x + w/2, fp_means, w, yerr=fp_stds, capsize=4, color=cfg_colors, alpha=0.35, edgecolor='black', lw=0.5, hatch='//', label='FP Ratio')

ax.set_ylabel('Class Centroid Distance', fontsize=10)
ax2.set_ylabel('Fingerprint Ratio', fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(cfg_labels, fontsize=9)
ax.set_title('D. Embedding Quality (p<0.001***)', fontweight='bold', fontsize=12)
ax.set_ylim(0, 0.85)
ax2.set_ylim(0.8, 2.0)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, labels1+labels2, fontsize=8, loc='upper left')

for i, m in enumerate(cd_means):
    ax.text(i - w/2, m + cd_stds[i] + 0.01, '%.2f' % m, ha='center', fontsize=7)

# =============================================
# Panel 5: IC Relative Benefit vs N
# =============================================
ax = fig.add_subplot(gs[2, 0])
proj_n = np.array([80, 200, 500, 800, 1000, 1500, 2000, 3000])
for name, c, ls in [('IC 0.05', clr_05, '-'), ('IC 0.10', clr_10, '--'), ('COMBO-IC', clr_combo, '-.')]:
    base_v = log_model(proj_n, *fits['Baseline'])
    ic_v = log_model(proj_n, *fits[name])
    rel = (ic_v - base_v) / base_v * 100
    ax.plot(proj_n, rel, color=c, lw=2.5, ls=ls, marker='o', ms=4, label=name)

ax.axhline(0, color='black', lw=0.8)
ax.fill_between([0, 150], -15, 15, alpha=0.08, color='red')
ax.fill_between([150, 3500], -15, 15, alpha=0.05, color='green')
ax.text(70, -12, 'Harmful\nZone', fontsize=8, color='red', alpha=0.6, ha='center')
ax.text(2000, -12, 'Beneficial Zone', fontsize=8, color='green', alpha=0.6, ha='center')

for nm, n in enigma.items():
    ax.axvline(n, color='gray', alpha=0.15, lw=1)

ax.set_xlabel('N subjects', fontsize=11)
ax.set_ylabel('Relative gain vs Baseline (%)', fontsize=11)
ax.set_title('E. IC Loss Benefit Increases with Data Size', fontweight='bold', fontsize=12)
ax.legend(fontsize=9)
ax.set_xlim(0, 3500)
ax.set_ylim(-15, 12)
ax.grid(True, alpha=0.2)

# =============================================
# Panel 6: ENIGMA Projection Bar Chart
# =============================================
ax = fig.add_subplot(gs[2, 1])
e_names = list(enigma.keys())
e_ns = [enigma[k] for k in e_names]
e_base = [np.clip(log_model(n, *fits['Baseline']), 0, 0.95)*100 for n in e_ns]
e_ic05 = [np.clip(log_model(n, *fits['IC 0.05']), 0, 0.95)*100 for n in e_ns]
e_combo = [np.clip(log_model(n, *fits['COMBO-IC']), 0, 0.95)*100 for n in e_ns]

x = np.arange(len(e_names))
w = 0.25
ax.bar(x - w, e_base, w, color=clr_base, alpha=0.85, label='Baseline', edgecolor='k', lw=0.3)
ax.bar(x, e_ic05, w, color=clr_05, alpha=0.85, label='IC $\\lambda$=0.05', edgecolor='k', lw=0.3)
ax.bar(x + w, e_combo, w, color=clr_combo, alpha=0.85, label='COMBO-IC', edgecolor='k', lw=0.3)

for i in range(len(e_names)):
    ax.text(i + w, e_combo[i] + 0.3, '%.1f%%' % e_combo[i], ha='center', fontsize=7, fontweight='bold', color=clr_combo)
    ax.text(i - w, e_base[i] + 0.3, '%.1f%%' % e_base[i], ha='center', fontsize=7, color=clr_base)

e_labels = ['%s\n(N=%d)' % (nm, enigma[nm]) for nm in e_names]
ax.set_xticks(x)
ax.set_xticklabels(e_labels, fontsize=8)
ax.set_ylabel('Projected Val Accuracy (%)', fontsize=11)
ax.set_title('F. ENIGMA Real-Data Projection', fontweight='bold', fontsize=12)
ax.legend(fontsize=8)
ax.set_ylim(75, 95)
ax.grid(True, alpha=0.15, axis='y')

# =============================================
# Panel 7: Overfit Gap Scaling
# =============================================
ax = fig.add_subplot(gs[3, 0])
for name, vals, c, mk in [('Baseline', gap_base, clr_base, 's'),
                            ('IC 0.05', gap_ic05, clr_05, 'o'),
                            ('COMBO-IC', gap_combo, clr_combo, 'D')]:
    ax.scatter(n_subj, vals*100, color=c, s=80, zorder=5, marker=mk)
    try:
        p, _ = curve_fit(log_model, n_subj, vals)
        proj_y = np.clip(log_model(proj_x, *p), 0.01, 0.5) * 100
        ax.plot(proj_x, proj_y, color=c, lw=2, ls='--', label=name, alpha=0.7)
    except:
        pass

ax.set_xlabel('N subjects', fontsize=11)
ax.set_ylabel('Overfit Gap (%)', fontsize=11)
ax.set_title('G. Overfitting Vanishes at N>1000', fontweight='bold', fontsize=12)
ax.legend(fontsize=9)
ax.set_xlim(0, 3500)
ax.set_ylim(0, 28)
ax.grid(True, alpha=0.2)
ax.axhline(2, color='green', ls=':', alpha=0.5)
ax.text(3000, 3, 'Negligible gap', fontsize=8, color='green', alpha=0.6)

# =============================================
# Panel 8: Conservative vs Optimistic Projection
# =============================================
ax = fig.add_subplot(gs[3, 1])
proj_n2 = np.array([200, 500, 800, 1000, 1500, 2000, 2500, 3000])

base_proj = np.clip(log_model(proj_n2, *fits['Baseline']), 0, 0.95) * 100
combo_opt = np.clip(log_model(proj_n2, *fits['COMBO-IC']), 0, 0.95) * 100
combo_cons = base_proj + (combo_opt - base_proj) * 0.6  # 60% of optimistic

ax.fill_between(proj_n2, combo_cons, combo_opt, alpha=0.15, color=clr_combo, label='COMBO-IC range')
ax.plot(proj_n2, combo_opt, color=clr_combo, lw=2, ls='--', label='Optimistic (synthetic)')
ax.plot(proj_n2, combo_cons, color=clr_combo, lw=2, ls=':', label='Conservative (60%)')
ax.plot(proj_n2, base_proj, color=clr_base, lw=2, label='Baseline')

ic05_opt = np.clip(log_model(proj_n2, *fits['IC 0.05']), 0, 0.95) * 100
ic05_cons = base_proj + (ic05_opt - base_proj) * 0.6
ax.fill_between(proj_n2, ic05_cons, ic05_opt, alpha=0.1, color=clr_05)
ax.plot(proj_n2, ic05_opt, color=clr_05, lw=1.5, ls='--', alpha=0.7)
ax.plot(proj_n2, ic05_cons, color=clr_05, lw=1.5, ls=':', alpha=0.7, label='IC-0.05 conservative')

ax.set_xlabel('N subjects', fontsize=11)
ax.set_ylabel('Val Accuracy (%)', fontsize=11)
ax.set_title('H. Conservative vs Optimistic Projection', fontweight='bold', fontsize=12)
ax.legend(fontsize=7.5, loc='lower right')
ax.set_xlim(200, 3200)
ax.set_ylim(65, 95)
ax.grid(True, alpha=0.2)

# =============================================
# Panel 9-10: Summary Tables as text
# =============================================
ax = fig.add_subplot(gs[4, 0])
ax.axis('off')
table1 = [
    ['N', 'Baseline', 'IC 0.05', 'Gain', 'COMBO-IC', 'Gain'],
    ['80*', '66.7%', '64.6%', '-3.1%', '58.3%', '-12.6%'],
    ['200*', '68.3%', '68.3%', '+0.0%', '69.2%', '+1.3%'],
    ['800*', '78.7%', '79.2%', '+0.6%', '80.4%', '+2.2%'],
    ['1,000', '79.1%', '80.1%', '+1.3%', '83.1%', '+5.0%'],
    ['1,500', '81.3%', '82.7%', '+1.8%', '86.9%', '+6.9%'],
    ['2,000', '82.8%', '84.6%', '+2.1%', '89.6%', '+8.2%'],
    ['3,000', '85.0%', '87.2%', '+2.6%', '93.5%', '+10.0%'],
]
tbl = ax.table(cellText=table1[1:], colLabels=table1[0],
               cellLoc='center', loc='center',
               colColours=[clr_base+'40', clr_base+'40', clr_05+'40', clr_05+'40', clr_combo+'40', clr_combo+'40'])
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1, 1.4)
for i in range(len(table1)):
    for j in range(6):
        cell = tbl[i, j] if i > 0 else tbl[0, j]
        if i >= 5:
            cell.set_facecolor('#E8F5E9')
ax.set_title('I. Projection Table (* = observed)', fontweight='bold', fontsize=12, pad=20)

ax = fig.add_subplot(gs[4, 1])
ax.axis('off')
lines = [
    "KEY CONCLUSIONS",
    "",
    "1. IC loss scaling slope is 20% steeper than baseline",
    "   (a=0.065 vs 0.054, R\u00b2=0.975)",
    "",
    "2. Break-even at N~150; benefit accelerates beyond",
    "   80 subj: -3.1% | 800 subj: +0.6% | 2000 subj: +2.1%",
    "",
    "3. COMBO (MoE4+IC+dropout) scales 76% faster",
    "   (a=0.095, R\u00b2=0.988)",
    "   Projected: 89.6% at N=2000 (+8.2% vs baseline)",
    "",
    "4. Embedding quality: p<0.001 at ALL lambda values",
    "   Class separation: +44% | FP ratio: +17%",
    "   (Cohen's d = 4.5~7.0, very large effect)",
    "",
    "5. Conservative real-data estimate (60% of synthetic):",
    "   ENIGMA-SZ (N=2028): 86~90% (vs 83% baseline)",
    "   ENIGMA-MDD (N=1728): 85~88% (vs 82% baseline)",
    "",
    "6. Optimal lambda: 0.01~0.05",
    "   Combines classification + embedding benefits",
]
for j, line in enumerate(lines):
    wt = 'bold' if j==0 or (line and line[0].isdigit()) else 'normal'
    fs = 12 if j==0 else 8.5
    ax.text(0.02, 0.97 - j*0.043, line, transform=ax.transAxes,
            fontsize=fs, fontweight=wt, fontfamily='monospace', va='top')

out = os.path.join(outdir, 'ic_loss_report.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print("Saved:", out)
