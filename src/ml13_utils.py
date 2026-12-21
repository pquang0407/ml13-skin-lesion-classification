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
import json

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


class PortableMetadataEncoder:
    """Cross-version pure-JSON/NumPy deterministic metadata encoder.

    Produces bit-for-bit identical float32 features to build_metadata_preprocessor()
    fit on the ISIC 2019 Train split, without relying on scikit-learn pickle/joblib.
    """

    def __init__(self, params: dict[str, Any]) -> None:
        self.age_median = float(params["age_median"])
        self.age_mean = float(params["age_mean"])
        self.age_scale = float(params["age_scale"])
        self.sex_categories = list(params["sex_categories"])
        self.site_categories = list(params["site_categories"])
        self.feature_names = list(params["feature_names"])
        self._sex_to_idx = {c: i for i, c in enumerate(self.sex_categories)}
        self._site_to_idx = {c: i for i, c in enumerate(self.site_categories)}

    @classmethod
    def from_json(cls, path: str | Path) -> "PortableMetadataEncoder":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    @property
    def dim(self) -> int:
        return 2 + len(self.sex_categories) + len(self.site_categories)

    def transform_single(
        self,
        age: float | None,
        sex: str | None,
        site: str | None,
    ) -> np.ndarray:
        age_missing = 1.0 if (age is None or pd.isna(age)) else 0.0
        age_val = self.age_median if age_missing == 1.0 else float(age)
        age_z = (age_val - self.age_mean) / self.age_scale

        vec = np.zeros(self.dim, dtype=np.float32)
        vec[0] = age_z
        vec[1] = age_missing

        sex_str = "Unknown" if (sex is None or pd.isna(sex) or str(sex).strip() in {"", "Không rõ"}) else str(sex)
        if sex_str in self._sex_to_idx:
            vec[2 + self._sex_to_idx[sex_str]] = 1.0

        site_offset = 2 + len(self.sex_categories)
        site_str = "Unknown" if (site is None or pd.isna(site) or str(site).strip() in {"", "Không rõ"}) else str(site)
        if site_str in self._site_to_idx:
            vec[site_offset + self._site_to_idx[site_str]] = 1.0
        return vec

    def transform_df(self, df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), self.dim), dtype=np.float32)
        ages = df["age_approx"].to_numpy()
        sexes = df["sex"].to_numpy()
        sites = df["anatom_site_general"].to_numpy()
        for i in range(len(df)):
            out[i] = self.transform_single(ages[i], sexes[i], sites[i])
        return out


def apply_logit_adjustment(
    logits: np.ndarray,
    train_priors: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Post-hoc Logit Adjustment (Menon et al., ICLR 2021): z_c - tau * log(pi_c)."""
    log_priors = np.log(np.clip(np.asarray(train_priors, dtype=np.float64), 1e-12, 1.0))
    return np.asarray(logits, dtype=np.float64) - float(tau) * log_priors[None, :]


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
        "threshold": float(best_t),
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
