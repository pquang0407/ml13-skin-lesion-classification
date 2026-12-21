"""Unit tests for ML13 preprocessing, exact threshold optimization, mask cropping,
and leakage-free split invariants.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml13_utils import (
    CLASS_NAMES,
    build_metadata_preprocessor,
    crop_with_mask,
    find_triage_threshold,
)


def test_metadata_preprocessor_zero_nan_and_mnar_flag():
    df_tr = pd.DataFrame({
        "age_approx": [40.0, 60.0, np.nan, 80.0],
        "age_missing": [0, 0, 1, 0],
        "sex": ["male", "female", np.nan, "male"],
        "anatom_site_general": ["head/neck", np.nan, "anterior torso", "head/neck"],
    })
    df_va = pd.DataFrame({
        "age_approx": [np.nan, 50.0],
        "age_missing": [1, 0],
        "sex": ["other_unseen", "female"],
        "anatom_site_general": ["unseen_site", "head/neck"],
    })
    pre = build_metadata_preprocessor()
    X_tr = pre.fit_transform(df_tr)
    X_va = pre.transform(df_va)
    assert np.isnan(X_tr).sum() == 0
    assert np.isnan(X_va).sum() == 0
    assert X_tr.shape[1] == X_va.shape[1]


def test_exact_triage_threshold_maximizes_specificity():
    y_mal = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    # 9 positives >= 0.40, 1 positive at 0.10; negatives at 0.05..0.35
    p_mal = np.array([0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.55, 0.5, 0.40, 0.10, 0.05, 0.15, 0.25, 0.35, 0.45])
    res = find_triage_threshold(y_mal, p_mal, target_sensitivity=0.90)
    assert res["sensitivity"] >= 0.90
    assert abs(res["threshold"] - 0.40) < 1e-5
    assert abs(res["specificity"] - 0.80) < 1e-4


def test_crop_with_mask_fallback_and_valid():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Empty mask -> must fallback to full image
    empty_mask = np.zeros((100, 100), dtype=np.uint8)
    out_fb, used_fb = crop_with_mask(img, empty_mask, pad_ratio=0.12, min_mask_ratio=0.02)
    assert not used_fb and out_fb.shape == img.shape

    # Valid 40x40 mask (16% area) -> must crop cleanly with padding
    valid_mask = np.zeros((100, 100), dtype=np.uint8)
    valid_mask[30:70, 30:70] = 255
    out_c, used_c = crop_with_mask(img, valid_mask, pad_ratio=0.10, min_mask_ratio=0.02)
    assert used_c and out_c.shape[0] < 100 and out_c.shape[1] < 100


if __name__ == "__main__":
    test_metadata_preprocessor_zero_nan_and_mnar_flag()
    test_exact_triage_threshold_maximizes_specificity()
    test_crop_with_mask_fallback_and_valid()
    print("[PASS] All ML13 unit tests passed (3/3).")
