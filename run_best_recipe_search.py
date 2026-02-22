"""MBBN Hyperparameter Sweep - GPU optimised (pre-loaded + AMP bf16)."""

import sys, os, time, json
import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_params import (generate_spatiotemporal_data, make_batches,
                               validate_data_quality)
from model import Transformer_Finetune_Three_Channels
from losses import Spatial_Difference_Loss, InstanceContrastiveLoss
from moe_layers import LoadBalancingLoss

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP_DTYPE = (torch.bfloat16
             if (torch.cuda.is_available()
                 and torch.cuda.get_device_capability(0)[0] >= 8)
             else torch.float16)

N_ROIS = 180
SEQ_LEN = 348
if SEQ_LEN % 12 != 0:
    SEQ_LEN = (SEQ_LEN // 12) * 12
DATA_KWARGS = dict(n_rois=N_ROIS, seq_len=SEQ_LEN, n_sites=4,
                   class_effect_d=0.30, site_effect_d=0.5, subject_sigma=0.18)

def build_model(cfg):
    kwargs = dict(
        intermediate_vec=N_ROIS, sequence_length=SEQ_LEN,
        transformer_dropout_rate=cfg['dropout'],
        spatiotemporal=True, spatial=False, temporal=False,
        pretrained_model_weights_path=None,
        finetune=False, finetune_test=False,
        target='diagnosis', fine_tune_task='binary_classification',
        step=2, visualization=False,
        fmri_type='divided_timeseries', ablation=None,
        transformer_hidden_layers=cfg['layers'],
        num_heads=cfg['heads'], use_moe=cfg['use_moe'],
        num_experts=cfg.get('num_experts', 4),
        top_k_experts=cfg.get('top_k', 2))
    model = Transformer_Finetune_Three_Channels(**kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, n_params

def train_one(cfg, train_batches, val_batches, n_epochs):
    model, n_params = build_model(cfg)
    task_loss_fn = nn.BCEWithLogitsLoss()
    spatial_loss_fn = Spatial_Difference_Loss(
        spat_diff_loss_type='minus_log',
        fmri_dividing_type='three_channels').to(device)
    all_params = list(model.parameters())
    ic_loss_fn = None
    if cfg.get('use_ic'):
        ic_loss_fn = InstanceContrastiveLoss(
            embedding_dim=N_ROIS, projection_dim=128,
            temperature=cfg.get('ic_temp', 0.07)).to(device)
        all_params += list(ic_loss_fn.parameters())
    lb_loss_fn = None
    if cfg['use_moe']:
        lb_loss_fn = LoadBalancingLoss(
            num_experts=cfg.get('num_experts', 4)).to(device)
    optimizer = torch.optim.AdamW(all_params, lr=cfg['lr'], weight_decay=cfg['wd'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    use_amp = (device.type == 'cuda')
    scaler = GradScaler('cuda', enabled=use_amp)
    lam_sp = cfg.get('lam_spatial', 0.1)
    lam_ic = cfg.get('lam_ic', 0.1)
    lam_lb = cfg.get('lam_lb', 0.01)
    history = defaultdict(list)
    best_val_acc, best_epoch = 0.0, 0
    for epoch in range(n_epochs):
        model.train()
        ep_loss, ep_correct, ep_total = 0.0, 0, 0
        for batch in train_batches:
            xh, xl, xu, labels = batch['x_h'], batch['x_l'], batch['x_u'], batch['labels']
            optimizer.zero_grad(set_to_none=True)
            with autocast('cuda', dtype=AMP_DTYPE, enabled=use_amp):
                out = model(xh, xl, xu)
                pred = out['binary_classification']
                loss = task_loss_fn(pred, labels)
                if 'high_spatial_attention' in out and lam_sp > 0:
                    ha = out['high_spatial_attention'].mean(dim=1)
                    la = out['low_spatial_attention'].mean(dim=1)
                    ua = out['ultralow_spatial_attention'].mean(dim=1)
                    loss = loss + lam_sp * spatial_loss_fn(ha, la, ua)
                if ic_loss_fn is not None and 'cls_embedding' in out:
                    loss = loss + lam_ic * ic_loss_fn(out['cls_embedding'], batch['subject_ids'])
                if lb_loss_fn is not None and 'moe_layers' in out:
                    loss = loss + lam_lb * lb_loss_fn(out['moe_layers'])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            ep_loss += loss.item()
            with torch.no_grad():
                ep_correct += ((torch.sigmoid(pred) > 0.5).float() == labels).sum().item()
            ep_total += labels.shape[0]
        scheduler.step()
        train_acc = ep_correct / ep_total
        train_loss = ep_loss / len(train_batches)
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad(), autocast('cuda', dtype=AMP_DTYPE, enabled=use_amp):
            for batch in val_batches:
                xh, xl, xu, labels = batch['x_h'], batch['x_l'], batch['x_u'], batch['labels']
                out = model(xh, xl, xu)
                pred = out['binary_classification']
                v_loss += task_loss_fn(pred, labels).item()
                v_correct += ((torch.sigmoid(pred) > 0.5).float() == labels).sum().item()
                v_total += labels.shape[0]
        val_acc = v_correct / max(v_total, 1)
        val_loss = v_loss / max(len(val_batches), 1)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    ep20 = min(19, n_epochs - 1)
    return dict(n_params=n_params, best_val_acc=best_val_acc, best_epoch=best_epoch,
        final_train_acc=history['train_acc'][-1], final_val_acc=history['val_acc'][-1],
        final_train_loss=history['train_loss'][-1], final_val_loss=history['val_loss'][-1],
        converge_ep5=history['val_acc'][min(4, n_epochs-1)],
        converge_ep10=history['val_acc'][min(9, n_epochs-1)],
        converge_ep20=history['val_acc'][ep20],
        overfit_gap=history['train_acc'][-1] - history['val_acc'][-1],
        history=dict(history))

SEARCH_SPACE = [
    dict(name='L1-H6-Dense', layers=1, heads=6, use_moe=False, dropout=0.1, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H6-Dense', layers=2, heads=6, use_moe=False, dropout=0.1, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H12-Dense', layers=2, heads=12, use_moe=False, dropout=0.1, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L4-H12-Dense', layers=4, heads=12, use_moe=False, dropout=0.1, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L1-H6-MoE4', layers=1, heads=6, use_moe=True, num_experts=4, top_k=2, dropout=0.1, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H12-MoE4', layers=2, heads=12, use_moe=True, num_experts=4, top_k=2, dropout=0.1, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H12-MoE8', layers=2, heads=12, use_moe=True, num_experts=8, top_k=2, dropout=0.1, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H12-lr5e-5', layers=2, heads=12, use_moe=False, dropout=0.1, lr=5e-5, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H12-lr5e-4', layers=2, heads=12, use_moe=False, dropout=0.1, lr=5e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H12-wd0.001', layers=2, heads=12, use_moe=False, dropout=0.1, lr=1e-4, wd=0.001, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H12-wd0.1', layers=2, heads=12, use_moe=False, dropout=0.1, lr=1e-4, wd=0.1, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H12-drop0.2', layers=2, heads=12, use_moe=False, dropout=0.2, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H12-drop0.3', layers=2, heads=12, use_moe=False, dropout=0.3, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='L2-H12-IC-0.1', layers=2, heads=12, use_moe=False, dropout=0.1, lr=1e-4, wd=0.01, use_ic=True, lam_spatial=0.1, lam_ic=0.1),
    dict(name='L2-H12-IC-0.05', layers=2, heads=12, use_moe=False, dropout=0.1, lr=1e-4, wd=0.01, use_ic=True, lam_spatial=0.1, lam_ic=0.05),
    dict(name='L2-H12-sp0.0', layers=2, heads=12, use_moe=False, dropout=0.1, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.0),
    dict(name='L2-H12-sp0.2', layers=2, heads=12, use_moe=False, dropout=0.1, lr=1e-4, wd=0.01, use_ic=False, lam_spatial=0.2),
    dict(name='COMBO-MoE4-IC-drop0.2', layers=2, heads=12, use_moe=True, num_experts=4, top_k=2, dropout=0.2, lr=1e-4, wd=0.01, use_ic=True, lam_spatial=0.1, lam_ic=0.05),
    dict(name='COMBO-L4-drop0.2-IC', layers=4, heads=12, use_moe=False, dropout=0.2, lr=1e-4, wd=0.01, use_ic=True, lam_spatial=0.1, lam_ic=0.05),
    dict(name='COMBO-L2-MoE4-lr5e4-IC', layers=2, heads=12, use_moe=True, num_experts=4, top_k=2, dropout=0.1, lr=5e-4, wd=0.01, use_ic=True, lam_spatial=0.1, lam_ic=0.1),
    dict(name='COMBO-L1-MoE4-drop0.2', layers=1, heads=6, use_moe=True, num_experts=4, top_k=2, dropout=0.2, lr=5e-4, wd=0.01, use_ic=False, lam_spatial=0.1),
    dict(name='COMBO-L2-drop0.3-wd001', layers=2, heads=12, use_moe=False, dropout=0.3, lr=1e-4, wd=0.001, use_ic=True, lam_spatial=0.05, lam_ic=0.05),
]

def run_sweep(n_subjects, n_windows, n_epochs, batch_size, noise_level=1.0, label="REALISTIC"):
    print(f"\n{'#'*70}")
    print(f"  SWEEP: {label}")
    print(f"  subj={n_subjects}  win={n_windows}  epochs={n_epochs}  bs={batch_size}")
    print(f"  Configs: {len(SEARCH_SPACE)}  |  AMP: {AMP_DTYPE}")
    print(f"{'#'*70}")
    data = generate_spatiotemporal_data(n_subjects=n_subjects, n_windows_per_subject=n_windows,
        noise_level=noise_level, **DATA_KWARGS)
    n_train = int(len(data) * 0.8)
    train_data, val_data = data[:n_train], data[n_train:]
    train_batches = make_batches(train_data, batch_size, device=device)
    val_batches = make_batches(val_data, batch_size, device=device)
    if device.type == 'cuda':
        gpu_mb = torch.cuda.memory_allocated() / 1024**2
        print(f"  GPU: train={len(train_batches)} val={len(val_batches)} batches ({gpu_mb:.0f} MB)")
    print(f"  Samples: {len(data)} (train={len(train_data)}, val={len(val_data)})")
    validate_data_quality(data, N_ROIS, verbose=True)
    results = []
    for i, cfg in enumerate(SEARCH_SPACE):
        name = cfg['name']
        torch.manual_seed(42); np.random.seed(42)
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        t0 = time.time()
        try:
            res = train_one(cfg, train_batches, val_batches, n_epochs)
            elapsed = time.time() - t0
            res['name'] = name; res['elapsed'] = elapsed
            res['config'] = {k: v for k, v in cfg.items() if k != 'name'}
            results.append(res)
            print(f"  [{i+1:2d}/{len(SEARCH_SPACE)}] {name:30s} "
                  f"val={res['best_val_acc']:.3f}@{res['best_epoch']:2d} "
                  f"train={res['final_train_acc']:.3f} gap={res['overfit_gap']:+.3f} "
                  f"{res['n_params']/1e6:.1f}M {elapsed:.0f}s")
        except Exception as e:
            print(f"  [{i+1:2d}/{len(SEARCH_SPACE)}] {name:30s} ERROR: {e}")
            import traceback; traceback.print_exc()
    return results

if __name__ == '__main__':
    print(f"Device: {device}")
    if torch.cuda.is_available(): print(f"GPU: {torch.cuda.get_device_name(0)}")
    results = run_sweep(n_subjects=800, n_windows=3, n_epochs=40, batch_size=16,
        noise_level=1.0, label="10x REALISTIC (800 subj, 2400 samples, bs=16)")
    ranked = sorted(results, key=lambda r: r['best_val_acc'], reverse=True)
    print(f"\n{'='*90}")
    print(f"  BEST RECIPE REPORT ({len(ranked)} configs)")
    print(f"{'='*90}")
    for rank, r in enumerate(ranked, 1):
        print(f"  {rank:2d}. {r['name']:30s} val={r['best_val_acc']:.3f}@{r['best_epoch']:2d} "
              f"train={r['final_train_acc']:.3f} gap={r['overfit_gap']:+.3f} "
              f"{r['n_params']/1e6:.1f}M {r['elapsed']:.0f}s")
    if ranked:
        b, c = ranked[0], ranked[0]['config']
        print(f"\n  === BEST: {b['name']} val={b['best_val_acc']:.3f}@ep{b['best_epoch']} ===")
        print(f"  L={c['layers']} H={c['heads']} moe={c['use_moe']} drop={c['dropout']} "
              f"lr={c['lr']} wd={c['wd']} gap={b['overfit_gap']:+.3f}")
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best_recipe_results_10x.json')
    save_data = [{k: v for k, v in r.items() if k != 'history'} for r in ranked]
    with open(out_path, 'w') as f: json.dump(save_data, f, indent=2, default=str)
    print(f"\n  Saved: {out_path}")
