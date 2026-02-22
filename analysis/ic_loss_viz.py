import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

base = '/home/juke/git/AI-CoScientist/data'
mbbn = None
for d in os.listdir(base):
    if 'enigma' in d:
        mbbn = os.path.join(base, d, 'MBBN')
        break
os.chdir(mbbn)
with open('ic_loss_analysis.json') as f:
    data = json.load(f)
def F(v):
    return float(v) if isinstance(v, str) else v
cfgs = ['No IC Loss', 'IC lambda=0.01', 'IC lambda=0.05', 'IC lambda=0.10']
clrs = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']
labs = ['No IC', '$\\lambda$=0.01', '$\\lambda$=0.05', '$\\lambda$=0.10']
fig = plt.figure(figsize=(20, 16))
gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.35)
fig.suptitle('Instance Contrastive (IC) Loss: Quantitative Analysis\nMBBN Transformer (L2-H12, 3.7M) | 200 subj, 600 samples', fontsize=16, fontweight='bold', y=0.98)
ax = fig.add_subplot(gs[0, 0])
va = [F(data[c]['best_val_acc']) for c in cfgs]
ta = [F(data[c]['final_train_acc']) for c in cfgs]
x = np.arange(4); w = 0.35
ax.bar(x-w/2, va, w, color=clrs, alpha=0.9, label='Val', edgecolor='k', lw=0.5)
ax.bar(x+w/2, ta, w, color=clrs, alpha=0.4, label='Train', edgecolor='k', lw=0.5)
ax.set_ylabel('Accuracy'); ax.set_title('Classification', fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9); ax.legend(fontsize=8)
ax.set_ylim(0.6, 0.85); ax.axhline(va[0], color='gray', ls='--', alpha=0.5)
for i in range(4): ax.text(i-w/2, va[i]+0.003, '%.3f'%va[i], ha='center', fontsize=8, fontweight='bold')
ax = fig.add_subplot(gs[0, 1])
gp = [F(data[c]['overfit_gap']) for c in cfgs]
ax.bar(x, gp, color=clrs, alpha=0.85, edgecolor='k', lw=0.5)
ax.set_ylabel('Train-Val'); ax.set_title('Overfit Gap (lower=better)', fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
for i in range(4): ax.text(i, gp[i]+0.001, '%+.3f'%gp[i], ha='center', fontsize=9, fontweight='bold')
ax = fig.add_subplot(gs[0, 2])
for i, c in enumerate(cfgs[1:], 1):
    curve = [F(v) for v in data[c]['ic_loss_curve']]
    ax.plot(range(len(curve)), curve, color=clrs[i], lw=2, label=labs[i])
ax.set_xlabel('Epoch'); ax.set_ylabel('IC Loss'); ax.set_title('IC Loss Convergence', fontweight='bold')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
ax = fig.add_subplot(gs[1, 0])
for i, c in enumerate(cfgs):
    ep = [m['epoch'] for m in data[c]['emb_metrics']]
    wi = [F(m['within_mean']) for m in data[c]['emb_metrics']]
    ax.plot(ep, wi, 'o-', color=clrs[i], lw=2, ms=5, label=labs[i])
ax.set_xlabel('Epoch'); ax.set_ylabel('Mean L2')
ax.set_title('Within-Subject Distance', fontweight='bold')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
ax = fig.add_subplot(gs[1, 1])
for i, c in enumerate(cfgs):
    ep = [m['epoch'] for m in data[c]['emb_metrics']]
    bt = [F(m['between_mean']) for m in data[c]['emb_metrics']]
    ax.plot(ep, bt, 'o-', color=clrs[i], lw=2, ms=5, label=labs[i])
ax.set_xlabel('Epoch'); ax.set_ylabel('Mean L2')
ax.set_title('Between-Subject Distance', fontweight='bold')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
ax = fig.add_subplot(gs[1, 2])
for i, c in enumerate(cfgs):
    ep = [m['epoch'] for m in data[c]['emb_metrics']]
    fp = [F(m['fingerprint_ratio']) for m in data[c]['emb_metrics']]
    ax.plot(ep, fp, 'o-', color=clrs[i], lw=2, ms=5, label=labs[i])
ax.set_xlabel('Epoch'); ax.set_ylabel('Between/Within')
ax.set_title('Fingerprint Ratio (higher=better)', fontweight='bold')
ax.legend(fontsize=8); ax.axhline(1.0, color='gray', ls='--', alpha=0.5); ax.grid(True, alpha=0.3)
ax = fig.add_subplot(gs[2, 0])
for i, c in enumerate(cfgs):
    ep = [m['epoch'] for m in data[c]['emb_metrics']]
    cd = [F(m['class_centroid_dist']) for m in data[c]['emb_metrics']]
    ax.plot(ep, cd, 'o-', color=clrs[i], lw=2, ms=5, label=labs[i])
ax.set_xlabel('Epoch'); ax.set_ylabel('L2 Distance')
ax.set_title('Class Centroid Distance', fontweight='bold')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
ax = fig.add_subplot(gs[2, 1])
mv = []
for c in cfgs:
    m = data[c]['emb_metrics'][-1]
    mv.append([F(data[c]['best_val_acc']), F(m['fingerprint_ratio']), F(m['class_centroid_dist']), 1.0-F(data[c]['overfit_gap'])])
mv = np.array(mv, dtype=float)
nv = mv.copy()
for j in range(4):
    mn, mx = nv[:,j].min(), nv[:,j].max()
    nv[:,j] = (nv[:,j]-mn)/(mx-mn) if mx>mn else 0.5
ml = ['Val Acc', 'FP Ratio', 'Class Sep', 'Regulariz.']
xm = np.arange(4); bw = 0.18
for i in range(4):
    ax.bar(xm+i*bw, nv[i], bw, color=clrs[i], alpha=0.85, label=labs[i], edgecolor='k', lw=0.3)
ax.set_xticks(xm+1.5*bw); ax.set_xticklabels(ml, fontsize=8)
ax.set_ylabel('Normalized'); ax.set_title('Multi-Metric Comparison', fontweight='bold')
ax.legend(fontsize=7, loc='upper right'); ax.set_ylim(0, 1.3)
ax = fig.add_subplot(gs[2, 2]); ax.axis('off')
bv=F(data['No IC Loss']['best_val_acc']); bstv=F(data['IC lambda=0.01']['best_val_acc'])
bg=F(data['No IC Loss']['overfit_gap']); bstg=F(data['IC lambda=0.10']['overfit_gap'])
bcd=F(data['No IC Loss']['emb_metrics'][-1]['class_centroid_dist']); bstcd=F(data['IC lambda=0.10']['emb_metrics'][-1]['class_centroid_dist'])
bfp=F(data['No IC Loss']['emb_metrics'][-1]['fingerprint_ratio']); bstfp=F(data['IC lambda=0.10']['emb_metrics'][-1]['fingerprint_ratio'])
lines=["KEY FINDINGS","","1. Classification: +%.3f val acc"%(bstv-bv),"   %.3f -> %.3f (best at 0.01)"%(bv,bstv),"","2. Regularization: -%.3f gap"%(bg-bstg),"   %.3f -> %.3f (%d%% less)"%(bg,bstg,int((bg-bstg)/bg*100)),"","3. Embedding Quality:","   Class sep: %.3f -> %.3f (+%d%%)"%(bcd,bstcd,int((bstcd-bcd)/bcd*100)),"   FP ratio: %.3f -> %.3f (+%d%%)"%(bfp,bstfp,int((bstfp-bfp)/bfp*100)),"","4. Sweet spot: lambda 0.01~0.05","   0.10: best embeddings","   but competes with task loss"]
for j, line in enumerate(lines):
    wt='bold' if j==0 or line.startswith(('1.','2.','3.','4.')) else 'normal'
    fs=11 if j==0 else 8.5
    ax.text(0.05, 0.95-j*0.055, line, transform=ax.transAxes, fontsize=fs, fontweight=wt, fontfamily='monospace', va='top')
out=os.path.join(os.path.dirname(mbbn), 'ic_loss_analysis.png')
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
print("Saved:", out)
