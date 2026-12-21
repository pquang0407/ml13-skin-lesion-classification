"""Reproducible frozen MobileNetV3-Small (576-dim) embedding extractor for ML13.

Generates cached .npz embeddings inside models/ so 02_baselines_and_features.ipynb
is 100% reproducible from a fresh Git clone:
  1. models/emb_mobilenetv3_full_train_val.npz   (Train=20,308, Val=2,448, Full 224x224)
  2. models/emb_mobilenetv3_maskcrop_sub.npz     (Stratified Train=3,898, Val=2,448, Mask-Crop pad=12%)

Usage:
  python src/extract_embeddings.py --data_dir ../archive --out_dir models
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ml13_utils import load_isic_metadata, crop_with_mask

IMAGENET_TF = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class _ISICDataset(Dataset):
    def __init__(self, df: pd.DataFrame, archive_dir: Path, use_mask_crop: bool = False):
        self.img_paths = [archive_dir / p for p in df["image_path"].tolist()]
        self.mask_paths = [archive_dir / p if pd.notna(p) else None for p in df["mask_path"].tolist()]
        self.use_mask_crop = use_mask_crop

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        bgr = cv2.imread(str(self.img_paths[idx]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        used_crop = 0
        if self.use_mask_crop and self.mask_paths[idx] is not None and self.mask_paths[idx].exists():
            mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)
            rgb, flag = crop_with_mask(rgb, mask, pad_ratio=0.12, min_mask_ratio=0.02)
            used_crop = int(flag)
        return IMAGENET_TF(rgb), used_crop


@torch.no_grad()
def _extract_array(
    model: torch.nn.Module,
    df: pd.DataFrame,
    archive_dir: Path,
    device: torch.device,
    use_mask_crop: bool = False,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    ds = _ISICDataset(df, archive_dir, use_mask_crop=use_mask_crop)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    embs, crops = [], []
    t0 = time.perf_counter()
    done = 0
    for xb, cb in dl:
        feat = model(xb.to(device)).cpu().numpy().astype(np.float32)
        embs.append(feat)
        crops.append(cb.numpy().astype(np.uint8))
        done += len(xb)
        if done % 5120 == 0 or done == len(ds):
            tag = "crop" if use_mask_crop else "full"
            print(f"  [{tag}] {done:,}/{len(ds):,} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return np.vstack(embs), np.concatenate(crops)


def ensure_embeddings(
    archive_dir: str | Path,
    out_dir: str | Path,
    seed: int = 42,
    batch_size: int = 128,
) -> tuple[Path, Path]:
    """Ensure both cached embedding .npz files exist, extracting them if missing."""
    arch = Path(archive_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    full_path = out / "emb_mobilenetv3_full_train_val.npz"
    crop_path = out / "emb_mobilenetv3_maskcrop_sub.npz"
    if full_path.exists() and crop_path.exists():
        return full_path, crop_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_isic_metadata(arch)
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)

    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.classifier = torch.nn.Identity()
    m = m.to(device).eval()

    if not full_path.exists():
        print(f"Extracting FULL MobileNetV3-Small embeddings on {device}...", flush=True)
        X_tr, _ = _extract_array(m, df_tr, arch, device, use_mask_crop=False, batch_size=batch_size)
        X_va, _ = _extract_array(m, df_va, arch, device, use_mask_crop=False, batch_size=batch_size)
        np.savez_compressed(
            full_path,
            X_train=X_tr, y_train=df_tr["y"].to_numpy(dtype=np.int64),
            X_val=X_va, y_val=df_va["y"].to_numpy(dtype=np.int64),
        )

    if not crop_path.exists():
        rng = np.random.default_rng(seed)
        idx_list = []
        for cls_i in range(8):
            cls_idx = np.where(df_tr["y"].to_numpy() == cls_i)[0]
            take = min(len(cls_idx), 600)
            idx_list.append(np.sort(rng.choice(cls_idx, size=take, replace=False)))
        sub_tr_idx = np.sort(np.concatenate(idx_list))
        df_tr_sub = df_tr.iloc[sub_tr_idx].reset_index(drop=True)
        print(f"Extracting MASK-CROP embeddings (train_sub={len(df_tr_sub):,}, val={len(df_va):,}) on {device}...", flush=True)
        Xc_tr, crop_tr_flags = _extract_array(m, df_tr_sub, arch, device, use_mask_crop=True, batch_size=batch_size)
        Xc_va, crop_va_flags = _extract_array(m, df_va, arch, device, use_mask_crop=True, batch_size=batch_size)
        np.savez_compressed(
            crop_path,
            sub_tr_idx=sub_tr_idx,
            X_train_crop=Xc_tr, y_train_crop=df_tr_sub["y"].to_numpy(dtype=np.int64),
            crop_tr_flags=crop_tr_flags,
            X_val_crop=Xc_va, y_val_crop=df_va["y"].to_numpy(dtype=np.int64),
            crop_va_flags=crop_va_flags,
        )

    return full_path, crop_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen MobileNetV3-Small embeddings for ML13")
    parser.add_argument("--data_dir", type=str, default="../archive")
    parser.add_argument("--out_dir", type=str, default="models")
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()
    full_p, crop_p = ensure_embeddings(args.data_dir, args.out_dir, batch_size=args.batch_size)
    print(f"[OK] Ready: {full_p} & {crop_p}")


if __name__ == "__main__":
    main()
