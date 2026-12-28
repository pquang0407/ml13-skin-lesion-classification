# -*- coding: utf-8 -*-
"""
Shared PyTorch Dataset, DataLoader worker seeding, Class Weights, Priors, and Samplers
for ISIC 2019 Original (ML13).
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Optional, Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .image_preprocessing import load_rgb_image
from .metadata_preprocessing import MetadataEncoder

CLASSES = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]
HIGH_RISK_CLASSES = ["AK", "BCC", "MEL", "SCC"]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_LABEL = {i: c for i, c in enumerate(CLASSES)}


def attach_image_paths(df: pd.DataFrame, image_root: str | Path, ext: str = ".jpg") -> pd.DataFrame:
    """Attach OS-independent image_path column from image IDs and image_root directory."""
    root = Path(image_root)
    out = df.copy()
    out["image_path"] = out["image"].apply(lambda img_id: str(root / f"{img_id}{ext}"))
    return out


def seed_everything(seed: int = 75):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def compute_class_weights_and_priors(labels_series: pd.Series) -> Dict:
    """Compute inverse weights, sqrt inverse weights, priors, and high-risk pos_weight on Train only."""
    n = len(labels_series)
    k = len(CLASSES)
    counts = {c: int((labels_series == c).sum()) for c in CLASSES}
    inv_w = {c: float(n / (k * counts[c])) for c in CLASSES}
    sqrt_w = {c: float(np.sqrt(inv_w[c])) for c in CLASSES}
    priors = {c: float(counts[c] / n) for c in CLASSES}

    n_pos = sum(counts[c] for c in HIGH_RISK_CLASSES)
    n_neg = n - n_pos
    pos_weight = float(n_neg / max(n_pos, 1))

    return {
        "n_train": n,
        "counts": counts,
        "inverse_weights": inv_w,
        "sqrt_weights": sqrt_w,
        "class_priors": priors,
        "high_risk_count": n_pos,
        "low_risk_count": n_neg,
        "risk_pos_weight": pos_weight,
    }


def build_weighted_sampler(labels_series: pd.Series, mode: str = "inverse", seed: int = 75) -> WeightedRandomSampler:
    """Build WeightedRandomSampler ('inverse' or 'sqrt') for Train epoch simulation / training."""
    stats = compute_class_weights_and_priors(labels_series)
    w_map = stats["inverse_weights"] if mode == "inverse" else stats["sqrt_weights"]
    sample_weights = labels_series.map(w_map).to_numpy(dtype=np.float64)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
        generator=gen,
    )


class ISIC2019OriginalDataset(Dataset):
    """
    Unified PyTorch Dataset for ISIC 2019 Original (Task 1 & Task 2 + Multi-task Risk Head).
    Returns dict:
      image:    float32 Tensor [3, H, W]
      metadata: float32 Tensor [14]
      label:    int64 Tensor scalar (0..7)
      risk:     float32 Tensor scalar (0.0 or 1.0)
      image_id: str (audit/tracking only)
      group_id: str (audit/tracking only)
      source:   str (audit/tracking only — NEVER fed to network)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        metadata_encoder: MetadataEncoder,
        transform: Callable,
        is_train: bool = False,
        meta_dropout_p: float = 0.25,
        precomputed_metadata: Optional[np.ndarray] = None,
        image_root: Optional[str | Path] = None,
        is_inference: bool = False,
    ):
        self.df = df.reset_index(drop=True).copy()
        if "image_path" not in self.df.columns:
            if image_root is None:
                raise ValueError("DataFrame has no 'image_path' column; pass image_root=<dir>.")
            self.df = attach_image_paths(self.df, image_root)

        self.metadata_encoder = metadata_encoder
        self.transform = transform
        self.is_train = is_train and (not is_inference)
        self.is_inference = is_inference
        self.meta_dropout_p = meta_dropout_p if self.is_train else 0.0

        self.paths = self.df["image_path"].tolist()
        self.image_ids = self.df["image"].tolist()
        self.group_ids = self.df["unified_group_id"].tolist() if "unified_group_id" in self.df.columns else ["INFER"] * len(self.df)
        self.sources = self.df["source"].tolist() if "source" in self.df.columns else ["UNKNOWN"] * len(self.df)

        if not is_inference and "label" in self.df.columns:
            self.labels = self.df["label"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
            self.risks = self.df["label"].isin(HIGH_RISK_CLASSES).to_numpy(dtype=np.float32)
        else:
            self.labels = np.full(len(self.df), -1, dtype=np.int64)
            self.risks = np.full(len(self.df), -1.0, dtype=np.float32)

        if precomputed_metadata is not None:
            self.meta_matrix = precomputed_metadata.astype(np.float32)
        else:
            self.meta_matrix = self.metadata_encoder.transform(self.df)
        self.unknown_vec = self.metadata_encoder.make_unknown_vector()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        rgb = load_rgb_image(self.paths[idx])
        img_tensor = self.transform(rgb)

        meta = self.meta_matrix[idx]
        if self.is_train and self.meta_dropout_p > 0.0 and random.random() < self.meta_dropout_p:
            meta = self.unknown_vec
        meta_tensor = torch.from_numpy(meta.copy()).float()

        return {
            "image": img_tensor,
            "metadata": meta_tensor,
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "risk": torch.tensor(self.risks[idx], dtype=torch.float32),
            "image_id": self.image_ids[idx],
            "group_id": self.group_ids[idx],
            "source": self.sources[idx],
        }
