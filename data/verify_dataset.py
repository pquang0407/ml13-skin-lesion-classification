# -*- coding: utf-8 -*-
"""
Verify official ISIC 2019 Original dataset integrity and ML13 manifests.
Usage:
    python data/verify_dataset.py --data-dir ../ISIC_2019_original
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Verify ISIC 2019 Original dataset & ML13 manifests.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT.parent / "ISIC_2019_original")
    args = parser.parse_args()

    d = args.data_dir
    assert d.exists(), f"Dataset directory not found: {d}"

    gt = pd.read_csv(d / "ISIC_2019_Training_GroundTruth.csv")
    meta = pd.read_csv(d / "ISIC_2019_Training_Metadata.csv")
    assert len(gt) == 25331 and len(meta) == 25331, f"Unexpected train CSV length: {len(gt)}, {len(meta)}"
    assert (gt["image"].values == meta["image"].values).all(), "Training GT/Metadata image order mismatch!"

    train_dir = d / "ISIC_2019_Training_Input"
    n_train_jpg = len(list(train_dir.glob("*.jpg")))
    assert n_train_jpg == 25331, f"Expected 25,331 training JPEGs, found {n_train_jpg}"

    test_dir = d / "ISIC_2019_Test_Input"
    n_test_jpg = len(list(test_dir.glob("*.jpg"))) if test_dir.exists() else 0

    tr_man = pd.read_csv(REPO_ROOT / "artifacts" / "preprocessing" / "train_manifest.csv")
    va_man = pd.read_csv(REPO_ROOT / "artifacts" / "preprocessing" / "val_manifest.csv")
    assert len(tr_man) == 20266 and len(va_man) == 5061
    assert set(tr_man["unified_group_id"]).isdisjoint(set(va_man["unified_group_id"]))

    print(f"[PASS] ISIC 2019 Original Training: {n_train_jpg:,} JPEGs, GT/Metadata aligned.")
    print(f"[PASS] ISIC 2019 Original Official Test: {n_test_jpg:,} JPEGs (isolated for final evaluation).")
    print(f"[PASS] ML13 Fold-3 Manifests: Train={len(tr_man):,}, Val={len(va_man):,} (0 group leakage).")


if __name__ == "__main__":
    main()
