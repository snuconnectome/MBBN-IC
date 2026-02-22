"""
MoE-MBBN Model Parameter Benchmark
====================================
Realistic multi-site fMRI synthetic data via latent factor model.
Matches ENIGMA-OCD data characteristics:
  - Small effect sizes (Cohen's d ~ 0.1-0.3 per connection)
  - Site effects LARGER than class effects
  - Large inter-subject variability (fingerprinting works)
  - 1/f temporal autocorrelation
  - Motion spike artifacts
  - Target: LR baseline ~60-75%, deep model ~70-82%
"""

import sys
import os
import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import Transformer_Finetune_Three_Channels
from losses import Spatial_Difference_Loss, InstanceContrastiveLoss
from moe_layers import MoEFFNLayer, LoadBalancingLoss

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ═══════════════════════════════════════════════════════════
#  1. Realistic Multi-Site fMRI Data Generator
#     (Latent Factor Model — ENIGMA-OCD Calibrated)
# ═══════════════════════════════════════════════════════════

NETWORK_DEFS = {
    'DMN': list(range(0, 40)),
    'FPN': list(range(40, 80)),
    'SAL': list(range(80, 100)),
    'MOT': list(range(100, 140)),
    'VIS': list(range(140, 180)),
}

_N_NETS = 5
_N_SUB_PER_NET = 2
_N_GLOBAL = 3
N_FACTORS = _N_NETS * _N_SUB_PER_NET + _N_GLOBAL  # 13

_TR = 0.8  # seconds

_BAND_SCALE = {
    'high': np.array([0.30, 0.25, 0.95, 0.90, 0.50, 0.45,
                       1.20, 1.10, 1.00, 0.95, 0.40, 0.30, 0.70],
                      dtype=np.float32),
    'low': np.array([1.00, 0.95, 0.65, 0.60, 0.90, 0.85,
                      0.50, 0.45, 0.55, 0.50, 0.90, 0.75, 0.40],
                     dtype=np.float32),
    'ultralow': np.array([1.20, 1.15, 0.25, 0.20, 0.70, 0.65,
                           0.20, 0.15, 0.25, 0.20, 1.30, 1.00, 0.15],
                          dtype=np.float32),
}

_BAND_FREQ = {
    'high':     (0.08, 0.25),
    'low':      (0.01, 0.08),
    'ultralow': (0.001, 0.01),
}


def _template_loadings(n_rois=180):
    """Population-average ROI-to-factor loading matrix."""
    L = np.zeros((n_rois, N_FACTORS), dtype=np.float32)

    for net_idx, (name, rois) in enumerate(NETWORK_DEFS.items()):
        f1, f2 = net_idx * 2, net_idx * 2 + 1
        n = max(len(rois) - 1, 1)
        for roi in rois:
            r = (roi - rois[0]) / n
            L[roi, f1] = 0.65 + 0.15 * np.sin(r * np.pi)
            L[roi, f2] = 0.30 + 0.10 * np.cos(r * np.pi * 0.7)

    for roi in NETWORK_DEFS['SAL']:
        L[roi, 2] += 0.12
        L[roi, 3] += 0.06
        L[roi, 0] += 0.08
    for roi in NETWORK_DEFS['MOT'][-10:]:
        L[roi, 8] += 0.05
    for roi in NETWORK_DEFS['VIS'][:10]:
        L[roi, 6] += 0.05

    for roi in range(n_rois):
        L[roi, 10] = 0.12
        L[roi, 11] = 0.08 * np.sin(roi / n_rois * np.pi)
        L[roi, 12] = 0.04
    return L


def _disease_modulation(subject_id, n_rois=180, d=0.30):
    """Per-subject heterogeneous disease loading modulation.

    Each patient gets a DIFFERENT expression of the OCD circuit:
    a small shared mean shift + large per-subject random variation.
    This ensures the disease is only weakly detectable at the population
    level, matching real ENIGMA-OCD where per-connection d ~ 0.1-0.3.
    """
    h = int.from_bytes(
        f"disease_{subject_id}".encode('utf-8'), 'little') % (2**31)
    rng = np.random.RandomState(h)
    delta = np.zeros((n_rois, N_FACTORS), dtype=np.float32)

    for roi in NETWORK_DEFS['SAL']:
        delta[roi, 2] += d * 0.06
        delta[roi, 3] += d * 0.03
    for roi in NETWORK_DEFS['DMN'][:25]:
        delta[roi, 0] -= d * 0.05
        delta[roi, 1] -= d * 0.025
    for roi in NETWORK_DEFS['MOT'][:15]:
        delta[roi, 6] += d * 0.04

    het_rois = (list(NETWORK_DEFS['SAL'])
                + list(NETWORK_DEFS['DMN'][:25])
                + list(NETWORK_DEFS['MOT'][:15]))
    for roi in het_rois:
        for f in [0, 2, 4, 6]:
            delta[roi, f] += rng.normal(0, d * 0.04)
    return delta


def _site_delta(site_id, n_rois=180, d=0.5):
    """Scanner/protocol bias — typically LARGER than disease effect
    (Fortin et al. 2018, Yu et al. 2018)."""
    rng = np.random.RandomState(site_id * 2027 + 13)
    delta = np.zeros((n_rois, N_FACTORS), dtype=np.float32)

    for net_idx, rois in enumerate(NETWORK_DEFS.values()):
        shift = rng.normal(0, d * 0.10)
        for roi in rois:
            delta[roi, net_idx * 2] += shift
            delta[roi, net_idx * 2 + 1] += shift * 0.5

    delta += rng.normal(0, d * 0.03,
                        (n_rois, N_FACTORS)).astype(np.float32)
    delta[:, 10] += rng.normal(0, d * 0.15)
    return delta


def _subject_delta(subject_id, n_rois=180, sigma=0.18):
    """Subject-specific 'brain fingerprint' (Finn et al. 2015).

    Subject variability is MUCH LARGER than class effect so that
    within-class heterogeneity exceeds the average group difference.
    """
    h = int.from_bytes(
        subject_id.encode('utf-8'), 'little') % (2**31)
    rng = np.random.RandomState(h)
    delta = np.zeros((n_rois, N_FACTORS), dtype=np.float32)

    for net_idx, rois in enumerate(NETWORK_DEFS.values()):
        f1, f2 = net_idx * 2, net_idx * 2 + 1
        for roi in rois:
            delta[roi, f1] += rng.normal(0, sigma * 2.0)
            delta[roi, f2] += rng.normal(0, sigma * 1.5)
        for other_idx in range(_N_NETS):
            if other_idx != net_idx:
                for roi in rois:
                    delta[roi, other_idx * 2] += rng.normal(
                        0, sigma * 0.5)

    for roi in range(n_rois):
        delta[roi, 10] += rng.normal(0, sigma * 0.8)
        delta[roi, 11] += rng.normal(0, sigma * 0.5)
        delta[roi, 12] += rng.normal(0, sigma * 0.3)
    return delta


def _generate_factors(seq_len, band, rng):
    """Smooth autocorrelated latent factors via frequency-domain synthesis."""
    freqs = np.fft.rfftfreq(seq_len, d=_TR)
    f_low, f_high = _BAND_FREQ[band]
    n_freq = len(freqs)

    mag = rng.normal(0, 1.0, (n_freq, N_FACTORS))
    ph = rng.uniform(0, 2 * np.pi, (n_freq, N_FACTORS))
    spectrum = mag * np.exp(1j * ph)

    mask = (freqs >= f_low) & (freqs <= f_high)
    spectrum[~mask, :] = 0

    f_safe = np.where(freqs > 0, freqs, 1.0)
    spectrum *= (1.0 / np.sqrt(f_safe))[:, np.newaxis]

    factors = np.fft.irfft(spectrum, n=seq_len, axis=0)
    stds = factors.std(axis=0, keepdims=True)
    stds = np.where(stds > 1e-8, stds, 1.0)
    factors /= stds
    return factors.astype(np.float32)


def _roi_noise(seq_len, n_rois, band, rng, scale=1.0):
    """Per-ROI temporally autocorrelated noise (1/f in-band)."""
    freqs = np.fft.rfftfreq(seq_len, d=_TR)
    f_low, f_high = _BAND_FREQ[band]
    n_freq = len(freqs)

    mag = rng.normal(0, scale, (n_freq, n_rois))
    ph = rng.uniform(0, 2 * np.pi, (n_freq, n_rois))
    spectrum = mag * np.exp(1j * ph)

    mask = (freqs >= f_low) & (freqs <= f_high)
    spectrum[~mask, :] = 0

    f_safe = np.where(freqs > 0, freqs, 1.0)
    spectrum *= (1.0 / np.sqrt(f_safe))[:, np.newaxis]

    noise = np.fft.irfft(spectrum, n=seq_len, axis=0)
    return noise.astype(np.float32)


def _motion_spikes(signal, n_spikes, rng, n_rois):
    """Spatially structured motion artifacts (Parkes et al. 2018)."""
    seq_len = signal.shape[0]
    for _ in range(n_spikes):
        t = rng.randint(1, seq_len - 1)
        center = rng.randint(0, n_rois)
        width = rng.randint(20, 60)
        lo = max(0, center - width // 2)
        hi = min(n_rois, center + width // 2)
        amp = rng.normal(0, 2.5, hi - lo)
        signal[t, lo:hi] += amp
        if t + 1 < seq_len:
            signal[t + 1, lo:hi] += amp * 0.3
    return signal


def generate_spatiotemporal_data(
    n_subjects=40,
    n_rois=180,
    seq_len=348,
    n_windows_per_subject=2,
    noise_level=1.0,
    seed=42,
    n_sites=4,
    class_effect_d=0.30,
    site_effect_d=0.5,
    subject_sigma=0.18,
    motion_range=(2, 8),
):
    """Generate realistic multi-site fMRI data via latent factor model.

    Generative model (per band b in {high, low, ultralow}):

      x^b(t) = F^b(t) * diag(scale^b) @ L_subject.T + noise^b(t) + motion

      L_subject = L_template + L_site + L_individual [+ L_disease if patient]

    Then z-normalized per ROI: x_i <- (x_i - mean) / std

    Subject IDs are assigned INDEPENDENTLY of class labels to prevent
    spurious hash-based correlation. Class labels are randomly shuffled
    (balanced 50/50) before being applied.

    Expected baseline performance:
      - Logistic Regression on FC (CV):  60-75%
      - Well-tuned Transformer:          70-82%
    """
    master_rng = np.random.RandomState(seed)

    L_template = _template_loadings(n_rois)
    site_deltas = [_site_delta(s, n_rois, site_effect_d)
                   for s in range(n_sites)]

    class_labels = np.array(
        [0] * (n_subjects // 2) + [1] * (n_subjects - n_subjects // 2))
    label_rng = np.random.RandomState(seed + 1)
    label_rng.shuffle(class_labels)

    bands = ['high', 'low', 'ultralow']
    data = []

    for subj_idx in range(n_subjects):
        subject_id = f"S{subj_idx:04d}"
        site_id = subj_idx % n_sites
        class_id = int(class_labels[subj_idx])

        L_base = (L_template
                  + site_deltas[site_id]
                  + _subject_delta(subject_id, n_rois, subject_sigma))

        if class_id == 1:
            L_base = L_base + _disease_modulation(
                subject_id, n_rois, class_effect_d)

        n_motion_base = motion_range[0] + (2 if class_id == 1 else 0)
        motion_extra = motion_range[1] - motion_range[0]

        for win_idx in range(n_windows_per_subject):
            win_seed = master_rng.randint(0, 2**31)
            win_rng = np.random.RandomState(win_seed)

            L_win = L_base + win_rng.normal(
                0, 0.03, L_base.shape).astype(np.float32)

            band_signals = {}
            for band in bands:
                factors = _generate_factors(seq_len, band, win_rng)
                scaled = factors * _BAND_SCALE[band][np.newaxis, :]
                signal = scaled @ L_win.T

                signal += _roi_noise(seq_len, n_rois, band, win_rng,
                                     scale=noise_level)

                n_spikes = (n_motion_base
                            + win_rng.randint(0, motion_extra + 1))
                signal = _motion_spikes(signal, n_spikes, win_rng, n_rois)

                mu = signal.mean(axis=0, keepdims=True)
                sd = signal.std(axis=0, keepdims=True) + 1e-8
                signal = (signal - mu) / sd
                band_signals[band] = signal.astype(np.float32)

            data.append({
                'x_h': torch.FloatTensor(band_signals['high']),
                'x_l': torch.FloatTensor(band_signals['low']),
                'x_u': torch.FloatTensor(band_signals['ultralow']),
                'label': class_id,
                'subject_id': subject_id,
                'site_id': site_id,
            })

    shuffle_rng = np.random.RandomState(seed)
    indices = list(range(len(data)))
    shuffle_rng.shuffle(indices)
    data = [data[i] for i in indices]
    return data


def make_batches(data, batch_size=8, device=None):
    """Create batches from data list.

    If *device* is given (e.g. ``torch.device('cuda')``), tensors are
    moved there once at batch-creation time, eliminating per-step
    CPU→GPU transfer overhead during training.
    """
    batches = []
    for i in range(0, len(data), batch_size):
        batch = data[i:i + batch_size]
        if len(batch) < 2:
            continue
        xh = torch.stack([d['x_h'] for d in batch])
        xl = torch.stack([d['x_l'] for d in batch])
        xu = torch.stack([d['x_u'] for d in batch])
        lb = torch.FloatTensor([d['label'] for d in batch]).unsqueeze(1)
        if device is not None:
            xh, xl, xu, lb = (xh.to(device), xl.to(device),
                              xu.to(device), lb.to(device))
        batches.append({
            'x_h': xh, 'x_l': xl, 'x_u': xu,
            'labels': lb,
            'subject_ids': [d['subject_id'] for d in batch],
        })
    return batches


def validate_data_quality(data, n_rois=180, verbose=True):
    """Diagnostic: FC statistics, class separability (CV), fingerprinting."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.decomposition import PCA

    labels = np.array([d['label'] for d in data])
    subject_ids = [d['subject_id'] for d in data]
    unique_subjects = sorted(set(subject_ids))
    subj_to_int = {s: i for i, s in enumerate(unique_subjects)}
    groups = np.array([subj_to_int[s] for s in subject_ids])

    triu_idx = np.triu_indices(n_rois, k=1)
    n_edges = len(triu_idx[0])

    fc_all = []
    for d in data:
        x = d['x_h'].numpy()
        fc = np.corrcoef(x.T)
        fc_all.append(fc[triu_idx])
    fc_all = np.array(fc_all)

    ctrl_fc = fc_all[labels == 0].mean(axis=0)
    ptnt_fc = fc_all[labels == 1].mean(axis=0)
    ctrl_std = fc_all[labels == 0].std(axis=0) + 1e-8
    ptnt_std = fc_all[labels == 1].std(axis=0) + 1e-8
    pooled_std = np.sqrt((ctrl_std**2 + ptnt_std**2) / 2)
    cohens_d = (ptnt_fc - ctrl_fc) / pooled_std

    n_splits = min(5, len(unique_subjects) // 4)
    if n_splits >= 2:
        sgkf = StratifiedGroupKFold(n_splits=n_splits)
        cv_accs = []
        for train_idx, test_idx in sgkf.split(fc_all, labels, groups):
            n_comp = min(50, len(train_idx) - 2)
            pca = PCA(n_components=n_comp)
            X_tr = pca.fit_transform(fc_all[train_idx])
            X_te = pca.transform(fc_all[test_idx])
            lr = LogisticRegression(C=0.1, max_iter=2000, solver='lbfgs')
            lr.fit(X_tr, labels[train_idx])
            cv_accs.append(lr.score(X_te, labels[test_idx]))
        lr_acc = float(np.mean(cv_accs))
        lr_std = float(np.std(cv_accs))
    else:
        lr_acc, lr_std = float('nan'), float('nan')

    by_subj = {}
    for i, sid in enumerate(subject_ids):
        by_subj.setdefault(sid, []).append(fc_all[i])
    within_corrs, between_corrs = [], []
    subj_list = [s for s in unique_subjects if len(by_subj[s]) >= 2]
    for sid in subj_list:
        windows = by_subj[sid]
        for a in range(len(windows)):
            for b in range(a + 1, len(windows)):
                r = np.corrcoef(windows[a], windows[b])[0, 1]
                within_corrs.append(r)
    for i in range(min(len(subj_list), 20)):
        for j in range(i + 1, min(len(subj_list), 20)):
            r = np.corrcoef(by_subj[subj_list[i]][0],
                            by_subj[subj_list[j]][0])[0, 1]
            between_corrs.append(r)

    site_ids = [d.get('site_id', 0) for d in data]
    has_sites = len(set(site_ids)) > 1

    if verbose:
        print(f"\n  --- Data Quality Report ---")
        print(f"  Samples: {len(data)} | Subjects: "
              f"{len(unique_subjects)} | Class balance: "
              f"{labels.mean():.2f}")
        print(f"  FC stats (high band, {n_edges} edges):")
        print(f"    Mean |FC|: {np.abs(fc_all).mean():.4f}  "
              f"Std: {fc_all.std():.4f}")
        print(f"  Class effect (Cohen's d):")
        print(f"    |d| mean: {np.abs(cohens_d).mean():.4f}  "
              f"median: {np.median(np.abs(cohens_d)):.4f}  "
              f"max: {np.abs(cohens_d).max():.4f}")
        print(f"    |d|>0.10: {(np.abs(cohens_d) > 0.10).sum()}  "
              f"|d|>0.20: {(np.abs(cohens_d) > 0.20).sum()}  "
              f"|d|>0.30: {(np.abs(cohens_d) > 0.30).sum()}")
        print(f"  LR accuracy ({n_splits}-fold subject-CV, PCA-50): "
              f"{lr_acc:.3f} (+/-{lr_std:.3f})")
        print(f"  Subject fingerprinting:")
        if within_corrs:
            print(f"    Within-subject FC corr:  "
                  f"{np.mean(within_corrs):.4f} "
                  f"(+/-{np.std(within_corrs):.4f})")
        if between_corrs:
            print(f"    Between-subject FC corr: "
                  f"{np.mean(between_corrs):.4f} "
                  f"(+/-{np.std(between_corrs):.4f})")
        if within_corrs and between_corrs:
            margin = np.mean(within_corrs) - np.mean(between_corrs)
            print(f"    Fingerprint margin:      {margin:+.4f}")
        if has_sites:
            site_arr = np.array(site_ids)
            n_st = len(set(site_ids))
            site_fc_means = [fc_all[site_arr == s].mean(axis=0)
                             for s in range(n_st)]
            site_diffs = []
            for a in range(n_st):
                for b in range(a + 1, n_st):
                    site_diffs.append(np.abs(
                        site_fc_means[a] - site_fc_means[b]).mean())
            class_diff = np.abs(ptnt_fc - ctrl_fc).mean()
            print(f"  Site vs Class effect:")
            print(f"    Mean |site FC diff|:  "
                  f"{np.mean(site_diffs):.4f}")
            print(f"    Mean |class FC diff|: {class_diff:.4f}")
            ratio = np.mean(site_diffs) / max(class_diff, 1e-8)
            print(f"    Ratio (site/class):   {ratio:.2f}x")

    return {
        'lr_accuracy': lr_acc,
        'lr_std': lr_std,
        'cohens_d_mean': float(np.abs(cohens_d).mean()),
        'cohens_d_max': float(np.abs(cohens_d).max()),
        'within_subj_corr': (float(np.mean(within_corrs))
                             if within_corrs else None),
        'between_subj_corr': (float(np.mean(between_corrs))
                              if between_corrs else None),
    }


# ═══════════════════════════════════════════════════════════
#  2. Model Configurations
# ═══════════════════════════════════════════════════════════

MODEL_CONFIGS = {
    'Small (Dense)': {
        'transformer_hidden_layers': 1,
        'num_heads': 6,
        'use_moe': False,
        'use_cont_loss': False,
    },
    'Medium (MoE-4)': {
        'transformer_hidden_layers': 2,
        'num_heads': 12,
        'use_moe': True,
        'num_experts': 4,
        'top_k_experts': 2,
        'use_cont_loss': True,
    },
    'Large (MoE-8)': {
        'transformer_hidden_layers': 2,
        'num_heads': 12,
        'use_moe': True,
        'num_experts': 8,
        'top_k_experts': 2,
        'use_cont_loss': True,
    },
}


def build_model(config_name, config, n_rois=180, seq_len=348):
    """Build model from config."""
    if seq_len % 12 != 0:
        seq_len = (seq_len // 12) * 12

    base_kwargs = {
        'intermediate_vec': n_rois,
        'sequence_length': seq_len,
        'transformer_dropout_rate': 0.1,
        'spatiotemporal': True,
        'spatial': False,
        'temporal': False,
        'pretrained_model_weights_path': None,
        'finetune': False,
        'finetune_test': False,
        'target': 'diagnosis',
        'fine_tune_task': 'binary_classification',
        'step': 2,
        'visualization': False,
        'fmri_type': 'divided_timeseries',
        'ablation': None,
    }
    base_kwargs.update(config)

    model = Transformer_Finetune_Three_Channels(**base_kwargs).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad)

    return model, total_params, trainable_params


if __name__ == '__main__':
    gpu_name = (torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else "CPU")
    print(f"\nDevice: {device} ({gpu_name})")

    data = generate_spatiotemporal_data(
        n_subjects=80, n_rois=180, seq_len=348,
        n_windows_per_subject=3, noise_level=1.0,
        n_sites=4, class_effect_d=0.30,
        site_effect_d=0.5, subject_sigma=0.18,
    )
    validate_data_quality(data, 180)
