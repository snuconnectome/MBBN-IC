"""IC Loss statistical validation: 5 seeds x 4 lambda conditions."""
import sys, os, time, json
import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict
from torch.amp import autocast, GradScaler
from scipy import stats

base = '/home/juke/git/AI-CoScientist/data'
mbbn = None
for d in os.listdir(base):
    if 'enigma' in d:
        mbbn = os.path.join(base, d, 'MBBN')
        break
os.chdir(mbbn)
sys.path.insert(0, mbbn)

from benchmark_params import generate_spatiotemporal_data, make_batches
from model import Transformer_Finetune_Three_Channels
from losses import InstanceContrastiveLoss

device = torch.device('cuda')
AMP_DTYPE = torch.bfloat16
N_ROIS, SEQ_LEN = 180, 348
N_SEEDS = 5
N_EPOCHS = 25
SEEDS = [42, 123, 456, 789, 2024]

print("=" * 70)
print("  IC Loss Statistical Validation")
print("  %d seeds x 4 conditions = %d runs" % (N_SEEDS, N_SEEDS * 4))
print("=" * 70, flush=True)

def build_model():
    kwargs = dict(
        intermediate_vec=N_ROIS, sequence_length=SEQ_LEN,
        transformer_dropout_rate=0.1,
        spatiotemporal=True, spatial=False, temporal=False,
        pretrained_model_weights_path=None,
        finetune=False, finetune_test=False,
        target='diagnosis', fine_tune_task='binary_classification',
        step=2, visualization=False,
        fmri_type='divided_timeseries', ablation=None,
        transformer_hidden_layers=2, num_heads=12,
        use_moe=False, num_experts=4, top_k_experts=2)
    return Transformer_Finetune_Three_Channels(**kwargs).to(device)

def extract_emb_metrics(model, batches):
    model.eval()
    embeddings, subj_ids, labels_list = [], [], []
    with torch.no_grad(), autocast('cuda', dtype=AMP_DTYPE):
        for batch in batches:
            out = model(batch['x_h'], batch['x_l'], batch['x_u'])
            if 'cls_embedding' in out:
                embeddings.append(out['cls_embedding'].float().cpu().numpy())
            subj_ids.extend(batch['subject_ids'])
            labels_list.extend(batch['labels'].cpu().numpy().flatten().tolist())
    if not embeddings:
        return {}
    emb = np.concatenate(embeddings, axis=0)
    subj_to_idx = defaultdict(list)
    for i, s in enumerate(subj_ids):
        subj_to_idx[s].append(i)
    within_dists, between_dists = [], []
    for s, idxs in subj_to_idx.items():
        if len(idxs) < 2: continue
        for a in range(len(idxs)):
            for b in range(a+1, len(idxs)):
                within_dists.append(np.linalg.norm(emb[idxs[a]] - emb[idxs[b]]))
    subj_list = [s for s in sorted(set(subj_ids)) if len(subj_to_idx[s]) >= 2]
    for i in range(min(len(subj_list), 30)):
        for j in range(i+1, min(len(subj_list), 30)):
            between_dists.append(np.linalg.norm(emb[subj_to_idx[subj_list[i]][0]] - emb[subj_to_idx[subj_list[j]][0]]))
    labels_arr = np.array(labels_list)
    ctrl_c = emb[labels_arr == 0].mean(axis=0)
    ptnt_c = emb[labels_arr == 1].mean(axis=0)
    wm = np.mean(within_dists) if within_dists else 0
    bm = np.mean(between_dists) if between_dists else 0
    return {'fp_ratio': bm / (wm + 1e-8), 'class_dist': np.linalg.norm(ctrl_c - ptnt_c)}

def train_one(seed, use_ic, lam_ic):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = generate_spatiotemporal_data(
        n_subjects=200, n_windows_per_subject=3,
        n_rois=N_ROIS, seq_len=SEQ_LEN, n_sites=4,
        class_effect_d=0.30, site_effect_d=0.5, subject_sigma=0.18)
    n_train = int(len(data) * 0.8)
    train_data, val_data = data[:n_train], data[n_train:]
    train_batches = make_batches(train_data, 16, device=device)
    val_batches = make_batches(val_data, 16, device=device)

    torch.manual_seed(seed)
    model = build_model()
    task_loss_fn = nn.BCEWithLogitsLoss()
    all_params = list(model.parameters())
    ic_loss_fn = None
    if use_ic:
        ic_loss_fn = InstanceContrastiveLoss(embedding_dim=N_ROIS, projection_dim=128, temperature=0.07).to(device)
        all_params += list(ic_loss_fn.parameters())
    optimizer = torch.optim.AdamW(all_params, lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)
    scaler = GradScaler('cuda')

    best_val, best_ep = 0.0, 0
    final_train = 0.0
    for epoch in range(N_EPOCHS):
        model.train()
        correct, total = 0, 0
        for batch in train_batches:
            xh, xl, xu, labels = batch['x_h'], batch['x_l'], batch['x_u'], batch['labels']
            optimizer.zero_grad(set_to_none=True)
            with autocast('cuda', dtype=AMP_DTYPE):
                out = model(xh, xl, xu)
                pred = out['binary_classification']
                loss = task_loss_fn(pred, labels)
                if ic_loss_fn is not None and 'cls_embedding' in out:
                    loss = loss + lam_ic * ic_loss_fn(out['cls_embedding'], batch['subject_ids'])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                correct += ((torch.sigmoid(pred) > 0.5).float() == labels).sum().item()
            total += labels.shape[0]
        scheduler.step()
        final_train = correct / total

        model.eval()
        vc, vt = 0, 0
        with torch.no_grad(), autocast('cuda', dtype=AMP_DTYPE):
            for batch in val_batches:
                out = model(batch['x_h'], batch['x_l'], batch['x_u'])
                pred = out['binary_classification']
                vc += ((torch.sigmoid(pred) > 0.5).float() == batch['labels']).sum().item()
                vt += batch['labels'].shape[0]
        va = vc / max(vt, 1)
        if va > best_val:
            best_val = va
            best_ep = epoch

    emb_m = extract_emb_metrics(model, val_batches)
    return {
        'best_val': best_val, 'best_ep': best_ep,
        'final_train': final_train, 'gap': final_train - best_val,
        'fp_ratio': emb_m.get('fp_ratio', 0),
        'class_dist': emb_m.get('class_dist', 0),
    }

configs = [
    (False, 0.0, "baseline"),
    (True, 0.01, "lam_0.01"),
    (True, 0.05, "lam_0.05"),
    (True, 0.10, "lam_0.10"),
]

all_results = {name: [] for _, _, name in configs}
total_runs = N_SEEDS * len(configs)
run_i = 0

for seed in SEEDS:
    for use_ic, lam, name in configs:
        run_i += 1
        t0 = time.time()
        res = train_one(seed, use_ic, lam)
        elapsed = time.time() - t0
        all_results[name].append(res)
        print("  [%2d/%2d] seed=%4d %-10s val=%.3f train=%.3f gap=%+.3f (%.0fs)" % (
            run_i, total_runs, seed, name, res['best_val'], res['final_train'], res['gap'], elapsed), flush=True)

# Statistical analysis
print("\n" + "=" * 70)
print("  STATISTICAL ANALYSIS (N=%d seeds)" % N_SEEDS)
print("=" * 70)

metrics = ['best_val', 'gap', 'class_dist', 'fp_ratio']
metric_names = ['Val Accuracy', 'Overfit Gap', 'Class Centroid Dist', 'Fingerprint Ratio']
config_names = ['baseline', 'lam_0.01', 'lam_0.05', 'lam_0.10']
config_labels = ['No IC', 'lam=0.01', 'lam=0.05', 'lam=0.10']

# Descriptive stats
print("\n  %-14s" % "Config", end="")
for mn in metric_names:
    print("  %20s" % mn, end="")
print()
print("  " + "-" * 14, end="")
for _ in metric_names:
    print("  " + "-" * 20, end="")
print()

desc_stats = {}
for ci, cn in enumerate(config_names):
    vals = all_results[cn]
    desc_stats[cn] = {}
    print("  %-14s" % config_labels[ci], end="")
    for m in metrics:
        arr = np.array([v[m] for v in vals])
        mean, std = arr.mean(), arr.std(ddof=1)
        desc_stats[cn][m] = (mean, std, arr)
        print("  %8.3f +/- %.3f" % (mean, std), end="")
    print()

# Paired t-tests vs baseline
print("\n  PAIRED T-TESTS vs BASELINE (two-tailed)")
print("  %-14s" % "Config", end="")
for mn in metric_names:
    print("  %20s" % mn, end="")
print()
print("  " + "-" * 14, end="")
for _ in metric_names:
    print("  " + "-" * 20, end="")
print()

for ci, cn in enumerate(config_names[1:], 1):
    print("  %-14s" % config_labels[ci], end="")
    for m in metrics:
        base_arr = desc_stats['baseline'][m][2]
        test_arr = desc_stats[cn][m][2]
        t_stat, p_val = stats.ttest_rel(test_arr, base_arr)
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        print("  t=%+5.2f p=%.3f %s" % (t_stat, p_val, sig), end="")
    print()

# Percentage improvement over baseline
print("\n  RELATIVE IMPROVEMENT vs BASELINE (%%)")
print("  %-14s" % "Config", end="")
for mn in metric_names:
    print("  %20s" % mn, end="")
print()
print("  " + "-" * 14, end="")
for _ in metric_names:
    print("  " + "-" * 20, end="")
print()

for ci, cn in enumerate(config_names[1:], 1):
    print("  %-14s" % config_labels[ci], end="")
    for m in metrics:
        bm = desc_stats['baseline'][m][0]
        tm = desc_stats[cn][m][0]
        if abs(bm) > 1e-8:
            pct = (tm - bm) / abs(bm) * 100
        else:
            pct = 0
        print("  %+18.1f%%" % pct, end="")
    print()

# Effect sizes (Cohen's d for paired samples)
print("\n  EFFECT SIZE (Cohen's d, paired)")
print("  %-14s" % "Config", end="")
for mn in metric_names:
    print("  %20s" % mn, end="")
print()
print("  " + "-" * 14, end="")
for _ in metric_names:
    print("  " + "-" * 20, end="")
print()

for ci, cn in enumerate(config_names[1:], 1):
    print("  %-14s" % config_labels[ci], end="")
    for m in metrics:
        base_arr = desc_stats['baseline'][m][2]
        test_arr = desc_stats[cn][m][2]
        diff = test_arr - base_arr
        d = diff.mean() / (diff.std(ddof=1) + 1e-10)
        mag = "large" if abs(d) > 0.8 else "medium" if abs(d) > 0.5 else "small"
        print("  d=%+5.2f (%s)" % (d, mag), end="")
    print()

# Save
out = {'desc_stats': {}, 'raw': {}}
for cn in config_names:
    out['desc_stats'][cn] = {}
    out['raw'][cn] = all_results[cn]
    for m in metrics:
        mean, std, arr = desc_stats[cn][m]
        out['desc_stats'][cn][m] = {'mean': float(mean), 'std': float(std), 'values': [float(x) for x in arr]}

with open('ic_loss_stat_validation.json', 'w') as f:
    json.dump(out, f, indent=2, default=str)
print("\n  Saved: ic_loss_stat_validation.json")
