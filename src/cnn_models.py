"""Reusable PyTorch CNN architectures, Temperature Scaling calibration,
Grad-CAM + AttentionInsideMask, and lesion-clustered Bootstrap CI for ML13.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from torchvision import models

from src.ml13_utils import CLASS_NAMES, MALIGNANT_INDICES, find_triage_threshold

MEL_IDX = CLASS_NAMES.index("MEL")


# ---------------------------------------------------------------------------
# 1. Exact Architecture Matching 03_cnn_finetuning.ipynb Checkpoints
# ---------------------------------------------------------------------------

class MultimodalSkinNet(nn.Module):
    def __init__(self, arch: str, meta_dim: int = 14, num_classes: int = 8, use_metadata: bool = False):
        super().__init__()
        self.arch = arch
        self.use_metadata = use_metadata
        if arch == "efficientnet_b0":
            base = models.efficientnet_b0(weights=None)
            feat_dim = base.classifier[1].in_features
            base.classifier = nn.Identity()
            self.backbone = base
        elif arch == "resnet50":
            base = models.resnet50(weights=None)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
            self.backbone = base
        else:
            raise ValueError(f"Unsupported arch: {arch}")

        if use_metadata:
            self.meta_mlp = nn.Sequential(
                nn.Linear(meta_dim, 64),
                nn.BatchNorm1d(64),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(64, 32),
                nn.SiLU(),
            )
            self.head = nn.Sequential(nn.Dropout(0.30), nn.Linear(feat_dim + 32, num_classes))
        else:
            self.meta_mlp = None
            self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(feat_dim, num_classes))

    def forward(self, x_img: torch.Tensor, x_meta: torch.Tensor | None = None) -> torch.Tensor:
        f_img = self.backbone(x_img)
        if self.use_metadata:
            f_meta = self.meta_mlp(x_meta)
            return self.head(torch.cat([f_img, f_meta], dim=1))
        return self.head(f_img)


# ---------------------------------------------------------------------------
# 2. Temperature Scaling, ECE, NLL, and Brier Score
# ---------------------------------------------------------------------------

def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def compute_nll(logits: np.ndarray, y_true: np.ndarray, temperature: float = 1.0) -> float:
    probs = softmax_np(logits, temperature=temperature)
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_brier_multiclass(probs: np.ndarray, y_true: np.ndarray) -> float:
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> tuple[float, list[dict[str, float]]]:
    """Expected Calibration Error (ECE) on top-class confidence + bin details for Reliability Diagram."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_conf = float(np.mean(conf[mask]))
            mean_acc = float(np.mean(acc[mask]))
            ece += (cnt / n) * abs(mean_acc - mean_conf)
            bins_info.append({"bin_mid": (lo + hi) / 2, "count": cnt, "conf": mean_conf, "acc": mean_acc})
    return float(ece), bins_info


def fit_temperature(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 on validation logits minimizing NLL."""
    res = minimize_scalar(
        lambda t: compute_nll(val_logits, y_val, temperature=t),
        bounds=(0.1, 10.0),
        method="bounded",
    )
    return float(res.x)


# ---------------------------------------------------------------------------
# 3. Cluster Bootstrap 95% CI by lesion_id
# ---------------------------------------------------------------------------

def cluster_bootstrap_test_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    lesion_ids: np.ndarray,
    threshold: float,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute point estimates and 95% percentile CI via cluster bootstrap grouped by lesion_id."""
    rng = np.random.default_rng(seed)
    y_pred = np.argmax(probs, axis=1)
    y_mal = np.isin(y_true, MALIGNANT_INDICES).astype(int)
    p_mal = probs[:, MALIGNANT_INDICES].sum(axis=1)
    pred_ref = (p_mal >= threshold).astype(int)

    # Map each unique cluster group to its row indices
    groups = {}
    for idx, gid in enumerate(lesion_ids):
        key = str(gid) if (gid is not None and str(gid) != "nan" and str(gid).strip() != "") else f"NOID_{idx}"
        groups.setdefault(key, []).append(idx)
    group_arrays = [np.array(v, dtype=np.int64) for v in groups.values()]
    n_groups = len(group_arrays)

    def _calc(idx_arr: np.ndarray) -> dict[str, float]:
        yt = y_true[idx_arr]
        yp = y_pred[idx_arr]
        pr = probs[idx_arr]
        ym = y_mal[idx_arr]
        pm = p_mal[idx_arr]
        rf = pred_ref[idx_arr]
        mel_m = yt == MEL_IDX
        return {
            "Accuracy": float(accuracy_score(yt, yp)),
            "Balanced_Acc": float(balanced_accuracy_score(yt, yp)),
            "Macro_F1": float(f1_score(yt, yp, average="macro", zero_division=0)),
            "Mal_AUC": float(roc_auc_score(ym, pm)) if len(np.unique(ym)) == 2 else float("nan"),
            "Sens_Pooled": float(rf[ym == 1].mean()) if np.any(ym == 1) else float("nan"),
            "Sens_MEL": float(rf[mel_m].mean()) if np.any(mel_m) else float("nan"),
            "Spec_Pooled": float((1 - rf[ym == 0]).mean()) if np.any(ym == 0) else float("nan"),
            "Referral_Rate": float(rf.mean()),
        }

    point = _calc(np.arange(len(y_true)))
    boot_vals = {k: [] for k in point}
    for _ in range(n_boot):
        chosen = rng.integers(0, n_groups, size=n_groups)
        idx_sample = np.concatenate([group_arrays[g] for g in chosen])
        m = _calc(idx_sample)
        for k, v in m.items():
            if np.isfinite(v):
                boot_vals[k].append(v)

    summary = {}
    for k, pt in point.items():
        arr = np.array(boot_vals[k], dtype=np.float64)
        summary[k] = {
            "point": round(pt, 4),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
        }
    return summary


# ---------------------------------------------------------------------------
# 4. White-box Grad-CAM & AttentionInsideMask
# ---------------------------------------------------------------------------

class ResNetGradCAM:
    """Clean PyTorch hook-based Grad-CAM on ResNet-50 layer4."""

    def __init__(self, model: MultimodalSkinNet):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        target_layer = model.backbone.layer4[-1]
        self._h1 = target_layer.register_forward_hook(self._save_act)
        self._h2 = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _m, _inp, out):
        self.activations = out.detach()

    def _save_grad(self, _m, _gin, gout):
        self.gradients = gout[0].detach()

    def generate(self, x_img: torch.Tensor, x_meta: torch.Tensor | None, target_class: int) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x_img, x_meta)
        score = logits[0, target_class]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=False))[0]  # (H, W)
        try:
            cam_np = cam.detach().cpu().numpy()
        except RuntimeError:
            cam_np = np.asarray(cam.detach().cpu().tolist(), dtype=np.float32)
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()
        cam_resized = cv2.resize(cam_np, (224, 224), interpolation=cv2.INTER_LINEAR)
        return np.clip(cam_resized, 0.0, 1.0)

    def close(self):
        self._h1.remove()
        self._h2.remove()


def compute_attention_inside_mask(cam_224: np.ndarray, mask_gray: np.ndarray | None) -> float:
    """Fraction of total Grad-CAM activation energy falling inside the lesion mask."""
    if mask_gray is None:
        return float("nan")
    if mask_gray.shape[:2] != (224, 224):
        mask_gray = cv2.resize(mask_gray, (224, 224), interpolation=cv2.INTER_NEAREST)
    fg = (mask_gray > 127).astype(np.float64)
    total = float(np.sum(cam_224))
    if total <= 1e-12 or fg.sum() == 0:
        return float("nan")
    return float(np.sum(cam_224 * fg) / total)
