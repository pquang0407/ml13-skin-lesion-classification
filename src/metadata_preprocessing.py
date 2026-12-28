# -*- coding: utf-8 -*-
"""
Leakage-free 14-dimensional clinical metadata encoder + Modality Dropout + Stress Test scenarios.
Fit strictly on Train split only.
"""
from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
import pandas as pd

SEX_CATEGORIES = ["female", "male", "unknown"]
SITE_CATEGORIES = [
    "anterior torso",
    "head/neck",
    "lateral torso",
    "lower extremity",
    "oral/genital",
    "palms/soles",
    "posterior torso",
    "upper extremity",
    "unknown",
]


class MetadataEncoder:
    """
    Encodes (age_approx, sex, anatom_site_general) into a 14-dim float32 vector:
      [0]     age_norm (median-imputed on Train, then z-scored using Train mean & population std)
      [1]     age_missing (1.0 if NaN else 0.0)
      [2..4]  sex one-hot: female, male, unknown
      [5..13] anatom_site_general one-hot: 8 known sites + unknown
    """

    def __init__(self):
        self.age_median_: Optional[float] = None
        self.age_mean_: Optional[float] = None
        self.age_std_: Optional[float] = None
        self.sex_categories_ = list(SEX_CATEGORIES)
        self.site_categories_ = list(SITE_CATEGORIES)
        self.feature_names_: List[str] = (
            ["age_norm", "age_missing"]
            + [f"sex_{c}" for c in self.sex_categories_]
            + [f"site_{c}" for c in self.site_categories_]
        )
        self._is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "MetadataEncoder":
        ages = pd.to_numeric(train_df["age_approx"], errors="coerce")
        self.age_median_ = float(ages.median())
        filled = ages.fillna(self.age_median_).to_numpy(dtype=np.float64)
        self.age_mean_ = float(filled.mean())
        self.age_std_ = float(filled.std(ddof=0))
        if self.age_std_ < 1e-8:
            self.age_std_ = 1.0
        self._is_fitted = True
        return self

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("MetadataEncoder must be fitted on Train before transform().")

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        n = len(df)
        out = np.zeros((n, 14), dtype=np.float32)

        ages = pd.to_numeric(df["age_approx"], errors="coerce")
        age_missing = ages.isna().to_numpy(dtype=np.float32)
        age_filled = ages.fillna(self.age_median_).to_numpy(dtype=np.float32)
        age_norm = (age_filled - self.age_mean_) / self.age_std_

        out[:, 0] = age_norm
        out[:, 1] = age_missing

        sex_vals = df["sex"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
        sex_map = {c: 2 + i for i, c in enumerate(self.sex_categories_)}
        for idx, s in enumerate(sex_vals):
            out[idx, sex_map.get(s, sex_map["unknown"])] = 1.0

        site_vals = df["anatom_site_general"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
        site_map = {c: 5 + i for i, c in enumerate(self.site_categories_)}
        for idx, loc in enumerate(site_vals):
            out[idx, site_map.get(loc, site_map["unknown"])] = 1.0

        return out

    def make_unknown_vector(self) -> np.ndarray:
        """Exact 14-dim representation of a sample with all 3 metadata fields missing."""
        self._check_fitted()
        vec = np.zeros(14, dtype=np.float32)
        vec[0] = float((self.age_median_ - self.age_mean_) / self.age_std_)
        vec[1] = 1.0  # age_missing = 1
        vec[2 + self.sex_categories_.index("unknown")] = 1.0
        vec[5 + self.site_categories_.index("unknown")] = 1.0
        return vec

    def apply_modality_dropout(self, meta_vec: np.ndarray, p: float = 0.25, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """With probability p, replace metadata vector with exact All-Unknown vector."""
        self._check_fitted()
        u = rng.random() if rng is not None else np.random.random()
        if u < p:
            return self.make_unknown_vector()
        return meta_vec.copy()

    def apply_stress_scenario(self, df: pd.DataFrame, scenario: str) -> np.ndarray:
        """
        Generate 14-dim metadata matrix under stress scenarios:
          - Full_Metadata
          - No_Age
          - No_Sex
          - No_Location
          - All_Unknown
        """
        mod = df[["age_approx", "sex", "anatom_site_general"]].copy()
        if scenario == "Full_Metadata":
            pass
        elif scenario == "No_Age":
            mod["age_approx"] = np.nan
        elif scenario == "No_Sex":
            mod["sex"] = np.nan
        elif scenario == "No_Location":
            mod["anatom_site_general"] = np.nan
        elif scenario == "All_Unknown":
            mod["age_approx"] = np.nan
            mod["sex"] = np.nan
            mod["anatom_site_general"] = np.nan
        else:
            raise ValueError(f"Unknown stress scenario: {scenario}")
        return self.transform(mod)

    def get_schema(self) -> Dict:
        self._check_fitted()
        return {
            "total_dim": 14,
            "feature_names": self.feature_names_,
            "age_median_train": self.age_median_,
            "age_mean_train_after_imputation": self.age_mean_,
            "age_std_train_after_imputation": self.age_std_,
            "sex_categories": self.sex_categories_,
            "site_categories": self.site_categories_,
            "unknown_vector": [round(float(x), 6) for x in self.make_unknown_vector()],
        }
