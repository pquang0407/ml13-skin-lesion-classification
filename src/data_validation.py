# -*- coding: utf-8 -*-
"""
Pipeline integrity and batch validation utilities for ML13 (ISIC 2019 Original).
"""
from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch


def validate_split_integrity(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    expected_train: Optional[int] = None,
    expected_val: Optional[int] = None,
) -> List[Dict]:
    """Run strict leakage and count assertions on Train/Val (works for any CV fold)."""
    checks = []

    def add(name: str, expected: str, actual: str, passed: bool):
        checks.append({"Kiem_tra": name, "Ky_vong": expected, "Thuc_te": actual, "Dat": passed})
        if not passed:
            raise AssertionError(f"Validation failed [{name}]: expected {expected}, got {actual}")

    if expected_train is not None:
        add("So anh Train", str(expected_train), str(len(train_df)), len(train_df) == expected_train)
    else:
        add("So anh Train (> 0)", "> 0", str(len(train_df)), len(train_df) > 0)

    if expected_val is not None:
        add("So anh Validation", str(expected_val), str(len(val_df)), len(val_df) == expected_val)
    else:
        add("So anh Validation (> 0)", "> 0", str(len(val_df)), len(val_df) > 0)

    n_conf = int(train_df["exclude_label_conflict"].sum() + val_df["exclude_label_conflict"].sum())
    add("Anh mau thuan nhan trong du lieu su dung", "0", str(n_conf), n_conf == 0)

    dup_img = len(set(train_df["image"]).intersection(set(val_df["image"])))
    add("Trung image giua Train/Val", "0", str(dup_img), dup_img == 0)

    dup_grp = len(set(train_df["unified_group_id"]).intersection(set(val_df["unified_group_id"])))
    add("Trung unified_group_id giua Train/Val", "0", str(dup_grp), dup_grp == 0)

    n_cls = train_df["label"].nunique()
    add("So lop benh", "8", str(n_cls), n_cls == 8)

    return checks


def validate_batch(batch: Dict, image_size: int) -> List[Dict]:
    """Verify tensor shapes, dtypes, and finiteness of a DataLoader batch."""
    img = batch["image"]
    meta = batch["metadata"]
    lbl = batch["label"]
    risk = batch["risk"]
    bsz = img.shape[0]

    checks = [
        ("Image shape", f"[{bsz}, 3, {image_size}, {image_size}]", str(list(img.shape)), list(img.shape) == [bsz, 3, image_size, image_size]),
        ("Image dtype", "torch.float32", str(img.dtype), img.dtype == torch.float32),
        ("Image finite (no NaN/Inf)", "True", str(bool(torch.isfinite(img).all())), bool(torch.isfinite(img).all())),
        ("Metadata shape", f"[{bsz}, 14]", str(list(meta.shape)), list(meta.shape) == [bsz, 14]),
        ("Metadata finite (no NaN/Inf)", "True", str(bool(torch.isfinite(meta).all())), bool(torch.isfinite(meta).all())),
        ("Label dtype", "torch.int64", str(lbl.dtype), lbl.dtype == torch.int64),
        ("Risk dtype", "torch.float32", str(risk.dtype), risk.dtype == torch.float32),
    ]
    out = []
    for k, exp, act, ok in checks:
        out.append({"Kiem_tra": k, "Ky_vong": exp, "Thuc_te": act, "Dat": ok})
        if not ok:
            raise AssertionError(f"Batch check failed [{k}]: expected {exp}, got {act}")
    return out
