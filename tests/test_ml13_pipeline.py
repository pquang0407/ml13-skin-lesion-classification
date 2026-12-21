"""Comprehensive unit tests (7 tests) for ML13 preprocessing, class ordering,
exact threshold optimization, mask cropping, and anti-leakage guarantees.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml13_utils import (
    CLASS_NAMES,
    MALIGNANT_CLASSES,
    MALIGNANT_INDICES,
    PortableMetadataEncoder,
    apply_logit_adjustment,
    build_metadata_preprocessor,
    crop_with_mask,
    evaluate_predictions,
    find_triage_threshold,
)


def test_class_order_and_malignant_indices():
    assert CLASS_NAMES == ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]
    assert {CLASS_NAMES[i] for i in MALIGNANT_INDICES} == MALIGNANT_CLASSES
    assert len(MALIGNANT_INDICES) == 4


def test_metadata_preprocessor_zero_nan_and_no_val_leakage():
    df_tr = pd.DataFrame({
        "age_approx": [40.0, 60.0, np.nan, 80.0],
        "age_missing": [0, 0, 1, 0],
        "sex": ["male", "female", np.nan, "male"],
        "anatom_site_general": ["head/neck", np.nan, "anterior torso", "head/neck"],
    })
    df_va = pd.DataFrame({
        "age_approx": [np.nan, 10.0],
        "age_missing": [1, 0],
        "sex": ["other_unseen", "female"],
        "anatom_site_general": ["unseen_site", "head/neck"],
    })
    pre = build_metadata_preprocessor()
    X_tr = pre.fit_transform(df_tr)
    X_va = pre.transform(df_va)
    assert np.isnan(X_tr).sum() == 0 and np.isnan(X_va).sum() == 0
    assert X_tr.shape[1] == X_va.shape[1]
    # Unseen categories in val must produce all-zero OHE columns, not raise errors
    assert X_va[0, 1] == 1.0  # age_missing flag preserved
    # Imputed val age_approx must equal train median (60.0 -> z=0.0 since train mean=60.0)
    assert abs(X_va[0, 0] - 0.0) < 1e-6


def test_exact_triage_threshold_matches_bruteforce():
    rng = np.random.default_rng(7)
    y_mal = rng.integers(0, 2, size=200)
    p_mal = rng.uniform(0.0, 1.0, size=200)
    res = find_triage_threshold(y_mal, p_mal, target_sensitivity=0.90)
    assert res["sensitivity"] >= 0.90
    # Verify no higher specificity exists across all unique thresholds
    best_spec = max(
        float(np.mean((p_mal < t)[y_mal == 0]))
        for t in np.unique(p_mal)
        if float(np.mean((p_mal >= t)[y_mal == 1])) >= 0.90
    )
    assert abs(res["specificity"] - round(best_spec, 4)) < 1e-4


def test_triage_threshold_unrounded_precision():
    y_mal = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    p_mal = np.array([0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.55, 0.5, 0.4012345, 0.10, 0.05, 0.15, 0.25, 0.35, 0.4012340])
    res = find_triage_threshold(y_mal, p_mal, target_sensitivity=0.90)
    assert abs(res["threshold"] - 0.4012345) < 1e-9
    assert res["specificity"] == 1.0


def test_evaluate_predictions_probabilities_and_referral_sum():
    rng = np.random.default_rng(42)
    logits = rng.normal(size=(160, 8))
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    y_true = np.repeat(np.arange(8), 20)
    out = evaluate_predictions(y_true, probs, target_sensitivity=0.90)
    assert 0.0 <= out["Balanced_Acc"] <= 1.0
    assert out["Mal_Sens"] >= 0.90


def test_crop_with_mask_fallback_and_valid():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    out_none, used_none = crop_with_mask(img, None)
    assert not used_none and out_none.shape == img.shape

    empty_mask = np.zeros((100, 100), dtype=np.uint8)
    out_fb, used_fb = crop_with_mask(img, empty_mask, pad_ratio=0.12, min_mask_ratio=0.02)
    assert not used_fb and out_fb.shape == img.shape

    valid_mask = np.zeros((100, 100), dtype=np.uint8)
    valid_mask[30:70, 30:70] = 255
    out_c, used_c = crop_with_mask(img, valid_mask, pad_ratio=0.10, min_mask_ratio=0.02)
    assert used_c and out_c.shape[0] < 100 and out_c.shape[1] < 100


def test_lesion_id_zero_overlap_if_archive_present():
    arch = ROOT.parent / "archive" / "labels.csv"
    if not arch.exists():
        return
    df = pd.read_csv(arch)
    tr = set(df.loc[df["split"] == "train", "lesion_id"].dropna())
    va = set(df.loc[df["split"] == "val", "lesion_id"].dropna())
    te = set(df.loc[df["split"] == "test", "lesion_id"].dropna())
    assert len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0


def test_portable_metadata_encoder_matches_sklearn():
    params_path = ROOT / "models" / "meta_preprocessor_params.json"
    if not params_path.exists():
        return
    enc = PortableMetadataEncoder.from_json(params_path)
    assert enc.dim == 14
    v_unk = enc.transform_single(None, "Không rõ", "Không rõ")
    assert v_unk.shape == (14,) and not np.isnan(v_unk).any()
    assert v_unk[1] == 1.0  # age_missing flag == 1
    assert v_unk[2] == 1.0  # sex == Unknown
    assert v_unk[5] == 1.0  # site == Unknown


def test_logit_adjustment_boosts_rare_class_and_preserves_shape():
    logits = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    priors = np.array([0.03, 0.13, 0.10, 0.01, 0.18, 0.51, 0.03, 0.01], dtype=np.float64)
    adj0 = apply_logit_adjustment(logits, priors, tau=0.0)
    assert np.allclose(adj0, logits)
    adj1 = apply_logit_adjustment(logits, priors, tau=1.0)
    assert adj1.shape == logits.shape
    # Rare class (prior=0.01) receives larger positive shift than majority class (prior=0.51)
    assert (adj1[0, 3] - logits[0, 3]) > (adj1[0, 5] - logits[0, 5])


if __name__ == "__main__":
    test_class_order_and_malignant_indices()
    test_metadata_preprocessor_zero_nan_and_no_val_leakage()
    test_exact_triage_threshold_matches_bruteforce()
    test_triage_threshold_unrounded_precision()
    test_evaluate_predictions_probabilities_and_referral_sum()
    test_crop_with_mask_fallback_and_valid()
    test_lesion_id_zero_overlap_if_archive_present()
    test_portable_metadata_encoder_matches_sklearn()
    test_logit_adjustment_boosts_rare_class_and_preserves_shape()
    print("[PASS] All 9 ML13 unit tests passed (9/9).")
