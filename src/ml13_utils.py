"""Shared preprocessing, masking, and evaluation utilities for ML13 (ISIC 2019).

Adheres strictly to the leakage-free Mốc 2 data contract:
- Fixed splits: Train (20,308) / Val (2,448) / Test (2,575)
- Metadata: age_approx (train median + age_missing flag + StandardScaler),
            sex & anatom_site_general ("Unknown" + OneHotEncoder(handle_unknown="ignore"))
- Primary metrics: Balanced Accuracy, Macro-F1, Macro ROC-AUC, per-class Recall
- Triage score: p_mal = p_AK + p_BCC + p_MEL + p_SCC (threshold t* tuned ONLY on val)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CLASS_NAMES = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
MALIGNANT_CLASSES = {"AK", "BCC", "MEL", "SCC"}
MALIGNANT_INDICES = [CLASS_TO_IDX[c] for c in ["AK", "BCC", "MEL", "SCC"]]


def load_isic_metadata(archive_dir: str | Path) -> pd.DataFrame:
    """Load labels.csv with derived source, is_malignant, and integer target y."""
    root = Path(archive_dir)
    df = pd.read_csv(root / "labels.csv")

    def _get_source(lid: Any) -> str:
        if pd.isna(lid) or str(lid).strip() == "":
            return "No_ID"
        s = str(lid).upper()
        if s.startswith("BCN"):
            return "BCN"
        if s.startswith("HAM"):
            return "HAM"
        if s.startswith("MSK"):
            return "MSK"
        return "Other"

    df["source"] = df["lesion_id"].apply(_get_source)
    df["is_malignant"] = df["label"].isin(MALIGNANT_CLASSES).astype(int)
    df["y"] = df["label"].map(CLASS_TO_IDX).astype(int)
    df["age_missing"] = df["age_approx"].isna().astype(int)
    return df


def build_metadata_preprocessor() -> ColumnTransformer:
    """Leakage-free metadata ColumnTransformer (must be fit ONLY on train)."""
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, ["age_approx"]),
            ("flag", "passthrough", ["age_missing"]),
            ("cat", cat_pipe, ["sex", "anatom_site_general"]),
        ],
        remainder="drop",
    )


def crop_with_mask(
    img_rgb: np.ndarray,
    mask_gray: np.ndarray | None,
    pad_ratio: float = 0.12,
    min_mask_ratio: float = 0.02,
) -> tuple[np.ndarray, bool]:
    """Crop lesion bounding box from binary mask with padding; fallback to full image
    if mask is missing or covers < min_mask_ratio of the image.
    Returns (cropped_rgb, used_crop).
    """
    if mask_gray is None:
        return img_rgb, False
    h, w = img_rgb.shape[:2]
    if mask_gray.shape[:2] != (h, w):
        mask_gray = cv2.resize(mask_gray, (w, h), interpolation=cv2.INTER_NEAREST)

    fg = mask_gray > 127
    if float(fg.mean()) < min_mask_ratio:
        return img_rgb, False

    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    py = int(round(bh * pad_ratio))
    px = int(round(bw * pad_ratio))
    y0 = max(0, y0 - py)
    y1 = min(h, y1 + py)
    x0 = max(0, x0 - px)
    x1 = min(w, x1 + px)
    if (y1 - y0) < 16 or (x1 - x0) < 16:
        return img_rgb, False
    return img_rgb[y0:y1, x0:x1], True


def find_triage_threshold(
    y_mal_true: np.ndarray,
    p_mal: np.ndarray,
    target_sensitivity: float = 0.90,
) -> dict[str, float]:
    """Find exact highest threshold t* over all unique predicted probabilities on
    validation that maximizes Specificity subject to Sensitivity >= target_sensitivity.
    """
    pos_mask = y_mal_true == 1
    neg_mask = y_mal_true == 0
    if not np.any(pos_mask) or not np.any(neg_mask):
        return {"threshold": 0.5, "sensitivity": 0.0, "specificity": 0.0}

    candidates = np.unique(p_mal)
    best_t = 0.0
    best_spec = -1.0
    best_sens = 1.0
    for t in candidates:
        pred = p_mal >= t
        sens = float(np.mean(pred[pos_mask]))
        if sens >= target_sensitivity:
            spec = float(np.mean(~pred[neg_mask]))
            if spec > best_spec or (spec == best_spec and t > best_t):
                best_t = float(t)
                best_spec = spec
                best_sens = sens
    return {
        "threshold": round(best_t, 5),
        "sensitivity": round(best_sens, 4),
        "specificity": round(best_spec, 4),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    target_sensitivity: float = 0.90,
) -> dict[str, Any]:
    """Compute full 8-class and malignant-triage metrics on validation."""
    y_pred = np.argmax(y_proba, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    try:
        macro_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
    except ValueError:
        macro_auc = float("nan")

    y_mal = np.isin(y_true, MALIGNANT_INDICES).astype(int)
    p_mal = y_proba[:, MALIGNANT_INDICES].sum(axis=1)
    mal_auc = float(roc_auc_score(y_mal, p_mal))
    triage = find_triage_threshold(y_mal, p_mal, target_sensitivity=target_sensitivity)
    per_class_rec = recall_score(y_true, y_pred, labels=list(range(len(CLASS_NAMES))), average=None, zero_division=0)

    return {
        "Accuracy": round(acc, 4),
        "Balanced_Acc": round(bal_acc, 4),
        "Macro_F1": round(macro_f1, 4),
        "Weighted_F1": round(weighted_f1, 4),
        "Macro_AUC": round(macro_auc, 4),
        "Mal_AUC": round(mal_auc, 4),
        "Triage_t": triage["threshold"],
        "Mal_Sens": triage["sensitivity"],
        "Mal_Spec_at_90Sens": triage["specificity"],
        "per_class_recall": {CLASS_NAMES[i]: round(float(per_class_rec[i]), 4) for i in range(len(CLASS_NAMES))},
    }
