"""Reproducible Test TTA-4 Logits Inference Script for ML13 (ISIC 2019).

Loads the 3 locked checkpoints (A1 EfficientNet-B0, B1 ResNet-50, D1 Multimodal ResNet-50)
and portable JSON metadata encoder (models/meta_preprocessor_params.json), runs 4-view TTA
on the official Test split (2,575 images), and saves models/test_logits_A1_B1_D1_tta4.npz.

Usage:
    python src/run_test_inference.py --archive_dir ../archive --batch_size 64
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml13_utils import PortableMetadataEncoder, load_isic_metadata
from src.cnn_models import MultimodalSkinNet

VAL_TF = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class TestSkinDataset(Dataset):
    def __init__(self, df, archive_dir: Path, x_meta: np.ndarray):
        self.paths = [archive_dir / p for p in df["image_path"].tolist()]
        self.x_meta = x_meta.astype(np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        bgr = cv2.imread(str(self.paths[idx]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return VAL_TF(rgb), torch.from_numpy(self.x_meta[idx])


@torch.no_grad()
def predict_tta4(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    for x_img, x_meta in loader:
        x_img = x_img.to(device)
        x_meta = x_meta.to(device)
        l0 = model(x_img, x_meta)
        l1 = model(torch.flip(x_img, dims=[3]), x_meta)
        l2 = model(torch.flip(x_img, dims=[2]), x_meta)
        l3 = model(torch.flip(x_img, dims=[2, 3]), x_meta)
        chunks.append((0.25 * (l0 + l1 + l2 + l3)).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive_dir", type=str, default="../archive")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    archive_dir = Path(args.archive_dir)
    models_dir = Path(args.models_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running Test TTA-4 inference on {device} ...")

    df_all = load_isic_metadata(archive_dir)
    df_te = df_all[df_all["split"] == "test"].reset_index(drop=True)
    enc = PortableMetadataEncoder.from_json(models_dir / "meta_preprocessor_params.json")
    x_meta_te = enc.transform_df(df_te)

    ds = TestSkinDataset(df_te, archive_dir, x_meta_te)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    specs = [
        ("logits_A1", "efficientnet_b0", False, "best_A1_effnet_wloss.pt"),
        ("logits_B1", "resnet50", False, "best_B1_resnet50_wloss.pt"),
        ("logits_D1", "resnet50", True, "best_D1_multimodal_fusion.pt"),
    ]
    out = {"y_test": df_te["y"].to_numpy().astype(np.int64)}
    for key, arch, use_meta, ckpt in specs:
        net = MultimodalSkinNet(arch, meta_dim=enc.dim, num_classes=8, use_metadata=use_meta).to(device)
        net.load_state_dict(torch.load(models_dir / ckpt, map_location=device))
        out[key] = predict_tta4(net, loader, device)
        print(f"  [DONE] {key}: {out[key].shape}")

    out_path = models_dir / "test_logits_A1_B1_D1_tta4.npz"
    np.savez_compressed(out_path, **out)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
