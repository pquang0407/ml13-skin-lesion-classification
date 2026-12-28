# -*- coding: utf-8 -*-
"""
Unit tests for ML13 ISIC 2019 Original shared preprocessing, augmentation,
metadata encoding, dataset, and split integrity modules.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.image_preprocessing import (
    direct_resize, aspect_preserving_pad, aspect_preserving_center_crop,
    detect_fov_mask, shades_of_gray, normalize_image, denormalize_tensor,
)
from src.augmentations import RandomVignette, build_train_transform, build_val_transform
from src.metadata_preprocessing import MetadataEncoder
from src.dataset import ISIC2019OriginalDataset, compute_class_weights_and_priors, CLASSES
from src.data_validation import validate_split_integrity, validate_batch

REPO_ROOT = Path(__file__).resolve().parent.parent
ART_DIR = REPO_ROOT / "artifacts" / "preprocessing"
SPLIT_DIR = REPO_ROOT / "data" / "splits_orig"


def test_split_and_manifests_integrity():
    tr = pd.read_csv(ART_DIR / "train_manifest.csv")
    va = pd.read_csv(ART_DIR / "val_manifest.csv")
    assert len(tr) == 20266
    assert len(va) == 5061
    assert tr["image"].is_unique and va["image"].is_unique
    assert set(tr["image"]).isdisjoint(set(va["image"]))
    assert set(tr["unified_group_id"]).isdisjoint(set(va["unified_group_id"]))
    tr["exclude_label_conflict"] = False
    va["exclude_label_conflict"] = False
    checks = validate_split_integrity(tr, va, expected_train=20266, expected_val=5061)
    assert all(c["Dat"] for c in checks)


def test_resize_and_denormalize_roundtrip():
    rng = np.random.default_rng(75)
    img = rng.integers(0, 256, size=(450, 600, 3), dtype=np.uint8)
    r0 = direct_resize(img, 320, "area")
    r1, info1 = aspect_preserving_pad(img, 320, "reflect", "area")
    r2, info2 = aspect_preserving_center_crop(img, 320, "area")
    assert r0.shape == (320, 320, 3)
    assert r1.shape == (320, 320, 3) and info1["pad_area_ratio"] > 0
    assert r2.shape == (320, 320, 3) and info2["crop_loss_ratio"] > 0

    norm_arr = normalize_image(r0)
    assert norm_arr.shape == (3, 320, 320) and np.isfinite(norm_arr).all()
    rec = denormalize_tensor(norm_arr)
    assert int(np.max(np.abs(r0.astype(np.int16) - rec.astype(np.int16)))) <= 1


def test_rrc_symmetry_on_nonsquare_ham_600x450():
    # Ensure square resize precedes RandomResizedCrop so 600x450 does not fallback to fixed center crop
    pipe = build_train_transform(image_size=320, level="AUG2")
    rng = np.random.default_rng(75)
    img_600x450 = rng.integers(0, 256, size=(450, 600, 3), dtype=np.uint8)
    outs = [pipe.apply_numpy(img_600x450) for _ in range(10)]
    assert all(o.shape == (320, 320, 3) for o in outs)
    # Must vary across random calls (not stuck on a single deterministic center crop)
    diffs = [not np.array_equal(outs[0], outs[k]) for k in range(1, 10)]
    assert sum(diffs) >= 8


def test_fov_vignette_and_shades_of_gray():
    img = np.full((256, 256, 3), 180, dtype=np.uint8)
    img[:20, :20] = 0
    fov, info = detect_fov_mask(img)
    assert fov.shape == (256, 256) and 0.0 < info["r_dark"] < 0.1
    rv = RandomVignette(p=1.0)
    out_v = rv.apply_with_params(img, alpha=0.3, power=2.0)
    assert out_v.shape == img.shape and out_v[0, 0, 0] <= img[0, 0, 0]
    sog, clip_r = shades_of_gray(img, power=6)
    assert sog.shape == img.shape and 0.0 <= clip_r <= 1.0


def test_metadata_encoder_14dim_and_modality_dropout():
    tr = pd.read_csv(ART_DIR / "train_manifest.csv")
    enc = joblib.load(ART_DIR / "metadata_encoder.joblib")
    X = enc.transform(tr.head(64))
    assert X.shape == (64, 14) and np.isfinite(X).all()
    assert np.allclose(X[:, 2:5].sum(axis=1), 1.0)
    assert np.allclose(X[:, 5:14].sum(axis=1), 1.0)
    unk = enc.make_unknown_vector()
    assert unk.shape == (14,) and unk[1] == 1.0 and unk[4] == 1.0 and unk[13] == 1.0
    dropped = enc.apply_modality_dropout(X[0], p=1.0)
    assert np.allclose(dropped, unk)


def test_class_weights_and_priors_match_artifacts():
    tr = pd.read_csv(ART_DIR / "train_manifest.csv")
    cw = compute_class_weights_and_priors(tr["label"])
    saved_cw = json.loads((ART_DIR / "class_weights.json").read_text(encoding="utf-8"))
    saved_cp = json.loads((ART_DIR / "class_priors.json").read_text(encoding="utf-8"))
    assert np.isclose(sum(saved_cp["class_priors"].values()), 1.0, atol=1e-4)
    for c in CLASSES:
        assert np.isclose(cw["inverse_weights"][c], saved_cw["inverse_weights"][c], atol=1e-4)
        assert np.isclose(cw["sqrt_weights"][c], saved_cw["sqrt_weights"][c], atol=1e-4)


def test_dataset_inference_mode_without_labels(tmp_path):
    # Create 2 synthetic JPEG images and verify inference mode works without label/group_id
    for img_id in ["SYN_001", "SYN_002"]:
        Image.fromarray(np.full((300, 400, 3), 128, dtype=np.uint8)).save(tmp_path / f"{img_id}.jpg")
    df_inf = pd.DataFrame({
        "image": ["SYN_001", "SYN_002"],
        "age_approx": [55.0, np.nan],
        "sex": ["female", np.nan],
        "anatom_site_general": ["head/neck", np.nan],
    })
    enc = joblib.load(ART_DIR / "metadata_encoder.joblib")
    ds = ISIC2019OriginalDataset(
        df_inf, enc, build_val_transform(224),
        is_train=False, image_root=tmp_path, is_inference=True,
    )
    sample = ds[0]
    batch = {
        "image": torch.stack([ds[0]["image"], ds[1]["image"]]),
        "metadata": torch.stack([ds[0]["metadata"], ds[1]["metadata"]]),
        "label": torch.stack([ds[0]["label"], ds[1]["label"]]),
        "risk": torch.stack([ds[0]["risk"], ds[1]["risk"]]),
    }
    checks = validate_batch(batch, image_size=224)
    assert all(c["Dat"] for c in checks)
    assert int(sample["label"].item()) == -1
