"""Bonus Experiment: Evaluate Locked E2 (TTA-4) & OOD Detector on Raw Unpreprocessed
ISIC 2019 Original Images vs Preprocessed 224x224 Pairs (n = 300 stratified Test images).

Downloads original full-resolution JPEGs from the official ISIC Archive S3 bucket into
../archive/raw_test_sample_300/ (local-only, excluded from Git), runs locked E2 (A1+B1+D1
with TTA-4 and T* = 1.0927) and MobileNetV3-Small OOD detector, and exports comparison CSVs.

Usage:
    python src/eval_raw_isic_images.py --archive_dir ../archive --n_samples 300
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml13_utils import CLASS_NAMES, MALIGNANT_INDICES, PortableMetadataEncoder, load_isic_metadata
from src.cnn_models import MultimodalSkinNet, compute_ece, compute_nll, softmax_np

VAL_TF = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def select_stratified_test_sample(df_te: pd.DataFrame, n_samples: int = 300, seed: int = 42) -> pd.DataFrame:
    """Select n_samples stratified by class while preferring distinct lesion_ids."""
    rng = np.random.default_rng(seed)
    counts = df_te["label"].value_counts()
    # Guarantee decent representation for rare classes, proportional for others
    alloc = {}
    for c in CLASS_NAMES:
        n_c = int(counts.get(c, 0))
        alloc[c] = min(n_c, max(15, int(round(n_samples * n_c / len(df_te)))))
    # Adjust NV to hit exact n_samples
    diff = sum(alloc.values()) - n_samples
    alloc["NV"] = max(20, alloc["NV"] - diff)

    chosen_idx = []
    for c in CLASS_NAMES:
        sub = df_te[df_te["label"] == c]
        k = alloc[c]
        # Prefer one image per unique lesion_id first
        known = sub.dropna(subset=["lesion_id"]).groupby("lesion_id", group_keys=False).apply(
            lambda g: g.sample(1, random_state=seed), include_groups=False
        )
        known_idx = known.index.to_numpy()
        other_idx = sub.index.difference(known_idx).to_numpy()
        rng.shuffle(known_idx)
        rng.shuffle(other_idx)
        pool = np.concatenate([known_idx, other_idx])
        chosen_idx.extend(pool[:k].tolist())

    return df_te.loc[sorted(chosen_idx)].copy()


def _download_one(isic_id: str, out_dir: Path) -> tuple[str, bool, int, int]:
    out_path = out_dir / f"{isic_id}.jpg"
    if out_path.exists() and out_path.stat().st_size > 1000:
        im = cv2.imread(str(out_path))
        if im is not None:
            return isic_id, True, im.shape[1], im.shape[0]
    url = f"https://isic-archive.s3.us-east-1.amazonaws.com/images/{isic_id}.jpg"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ML13-Academic-Research/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        out_path.write_bytes(data)
        im = cv2.imread(str(out_path))
        if im is not None:
            return isic_id, True, im.shape[1], im.shape[0]
    except Exception:
        pass
    return isic_id, False, 0, 0


class PairDataset(Dataset):
    def __init__(self, paths: list[Path], x_meta: np.ndarray):
        self.paths = paths
        self.x_meta = x_meta.astype(np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        bgr = cv2.imread(str(self.paths[idx]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return VAL_TF(rgb), torch.from_numpy(self.x_meta[idx])


@torch.no_grad()
def infer_tta4(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    for x_img, x_meta in loader:
        x_img, x_meta = x_img.to(device), x_meta.to(device)
        l0 = model(x_img, x_meta)
        l1 = model(torch.flip(x_img, dims=[3]), x_meta)
        l2 = model(torch.flip(x_img, dims=[2]), x_meta)
        l3 = model(torch.flip(x_img, dims=[2, 3]), x_meta)
        chunks.append((0.25 * (l0 + l1 + l2 + l3)).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


@torch.no_grad()
def compute_ood_sims(paths: list[Path], ood_protos: np.ndarray, device: torch.device) -> np.ndarray:
    net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1).to(device)
    net.classifier = torch.nn.Identity()
    net.eval()
    ds = PairDataset(paths, np.zeros((len(paths), 1), dtype=np.float32))
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    embs = []
    for x_img, _ in loader:
        embs.append(net(x_img.to(device)).cpu().numpy())
    embs = np.concatenate(embs, axis=0)
    embs_n = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
    return (embs_n @ ood_protos.T).max(axis=1).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive_dir", type=str, default="../archive")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--n_samples", type=int, default=300)
    args = parser.parse_args()

    archive_dir = Path(args.archive_dir)
    models_dir = Path(args.models_dir)
    tab_dir = ROOT / "reports" / "tables"
    raw_dir = archive_dir / f"raw_test_sample_{args.n_samples}"
    raw_dir.mkdir(parents=True, exist_ok=True)

    df_all = load_isic_metadata(archive_dir)
    df_te = df_all[df_all["split"] == "test"].reset_index(drop=True)
    sub = select_stratified_test_sample(df_te, n_samples=args.n_samples, seed=42)
    orig_indices = sub.index.to_numpy()

    print(f"[1/4] Downloading {len(sub)} raw ISIC 2019 original images into {raw_dir} ...")
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_download_one, iid, raw_dir) for iid in sub["image"].tolist()]
        for f in concurrent.futures.as_completed(futs):
            iid, ok, w, h = f.result()
            results[iid] = (ok, w, h)

    sub["raw_ok"] = [results[i][0] for i in sub["image"]]
    sub["raw_w"] = [results[i][1] for i in sub["image"]]
    sub["raw_h"] = [results[i][2] for i in sub["image"]]
    sub = sub[sub["raw_ok"]].copy()
    valid_orig_idx = sub.index.to_numpy()
    sub = sub.reset_index(drop=True)
    print(f"      Successfully downloaded: {len(sub)} / {args.n_samples} images "
          f"(median res: {int(sub['raw_w'].median())}x{int(sub['raw_h'].median())})")

    # Load locked config & portable encoder
    with open(models_dir / "locked_deployment_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    T_star = float(cfg["temperature"])
    th_p1 = float(cfg["policies"]["P1"]["threshold"])
    enc = PortableMetadataEncoder.from_json(models_dir / "meta_preprocessor_params.json")
    x_meta_sub = enc.transform_df(sub)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_paths = [raw_dir / f"{iid}.jpg" for iid in sub["image"].tolist()]
    pre_paths = [archive_dir / p for p in sub["image_path"].tolist()]
    raw_loader = DataLoader(PairDataset(raw_paths, x_meta_sub), batch_size=32, shuffle=False, num_workers=0)

    print(f"[2/4] Running locked E2 (A1 + B1 + D1, TTA-4) on {len(sub)} raw images ({device}) ...")
    logits_raw = {}
    for key, arch, use_meta, ckpt in [
        ("logits_A1", "efficientnet_b0", False, "best_A1_effnet_wloss.pt"),
        ("logits_B1", "resnet50", False, "best_B1_resnet50_wloss.pt"),
        ("logits_D1", "resnet50", True, "best_D1_multimodal_fusion.pt"),
    ]:
        net = MultimodalSkinNet(arch, meta_dim=enc.dim, num_classes=8, use_metadata=use_meta).to(device)
        net.load_state_dict(torch.load(models_dir / ckpt, map_location=device))
        logits_raw[key] = infer_tta4(net, raw_loader, device)
        print(f"      Done {key}")

    e2_raw = 0.15 * logits_raw["logits_A1"] + 0.35 * logits_raw["logits_B1"] + 0.50 * logits_raw["logits_D1"]

    # Preprocessed exact logits from saved test TTA-4 cache
    tl_pre = np.load(models_dir / "test_logits_A1_B1_D1_tta4.npz")
    e2_pre = (
        0.15 * tl_pre["logits_A1"][valid_orig_idx]
        + 0.35 * tl_pre["logits_B1"][valid_orig_idx]
        + 0.50 * tl_pre["logits_D1"][valid_orig_idx]
    )

    print(f"[3/4] Running MobileNetV3-Small OOD detector on both Preprocessed and Raw pairs ...")
    ood_npz = np.load(models_dir / "ood_mobilenetv3_reference.npz")
    ood_protos = ood_npz["prototypes"].astype(np.float32)
    p01, p05 = float(ood_npz["val_p01"]), float(ood_npz["val_p05"])
    ood_pre = compute_ood_sims(pre_paths, ood_protos, device)
    ood_raw = compute_ood_sims(raw_paths, ood_protos, device)

    np.savez_compressed(
        models_dir / "raw_test_sample_300_logits_tta4.npz",
        orig_test_indices=valid_orig_idx,
        y_true=sub["y"].to_numpy(dtype=np.int64),
        e2_pre=e2_pre,
        e2_raw=e2_raw,
        ood_pre=ood_pre,
        ood_raw=ood_raw,
    )

    y_true = sub["y"].to_numpy(dtype=np.int64)
    y_mal = np.isin(y_true, MALIGNANT_INDICES).astype(int)
    mel_idx = CLASS_NAMES.index("MEL")

    pr_pre = softmax_np(e2_pre, temperature=T_star)
    pr_raw = softmax_np(e2_raw, temperature=T_star)
    pmal_pre = pr_pre[:, MALIGNANT_INDICES].sum(axis=1)
    pmal_raw = pr_raw[:, MALIGNANT_INDICES].sum(axis=1)
    pred_pre, pred_raw = pr_pre.argmax(axis=1), pr_raw.argmax(axis=1)
    ref_pre, ref_raw = pmal_pre >= th_p1, pmal_raw >= th_p1

    def _row(tag, logits_arr, pr_arr, pmal_arr, pred_arr, ref_arr, ood_arr):
        mel_mask = y_true == mel_idx
        return {
            "Dau_vao": tag,
            "n_Images": len(y_true),
            "n_Lesion_Clusters": int(sub["lesion_id"].dropna().nunique() + sub["lesion_id"].isna().sum()),
            "BalAcc": round(float(balanced_accuracy_score(y_true, pred_arr)), 4),
            "Macro_F1": round(float(f1_score(y_true, pred_arr, average="macro", zero_division=0)), 4),
            "Mal_AUC": round(float(roc_auc_score(y_mal, pmal_arr)), 4),
            "Sens_P1": round(float(np.mean(ref_arr[y_mal == 1])), 4),
            "Sens_MEL_P1": round(float(np.mean(ref_arr[mel_mask])), 4),
            "Spec_P1": round(float(np.mean(~ref_arr[y_mal == 0])), 4),
            "ECE": round(float(compute_ece(pr_arr, y_true)[0]), 4),
            "NLL": round(float(compute_nll(logits_arr, y_true, temperature=T_star)), 4),
            "OOD_Reject_p01_pct": round(float(np.mean(ood_arr < p01) * 100.0), 2),
            "OOD_Warn_p05_pct": round(float(np.mean(ood_arr < p05) * 100.0), 2),
        }

    cmp_df = pd.DataFrame([
        _row("Preprocessed_224 (Kaggle)", e2_pre, pr_pre, pmal_pre, pred_pre, ref_pre, ood_pre),
        _row("Raw_Original_ISIC (Chua tien xu ly)", e2_raw, pr_raw, pmal_raw, pred_raw, ref_raw, ood_raw),
    ])
    cmp_df.to_csv(tab_dir / "t04i_raw_vs_preprocessed_test.csv", index=False)

    manifest = pd.DataFrame({
        "image": sub["image"],
        "lesion_id": sub["lesion_id"],
        "source": sub["source"],
        "label": sub["label"],
        "raw_w": sub["raw_w"],
        "raw_h": sub["raw_h"],
        "pre_pred": [CLASS_NAMES[i] for i in pred_pre],
        "raw_pred": [CLASS_NAMES[i] for i in pred_raw],
        "pre_p_mal": np.round(pmal_pre, 4),
        "raw_p_mal": np.round(pmal_raw, 4),
        "pre_ood_sim": np.round(ood_pre, 4),
        "raw_ood_sim": np.round(ood_raw, 4),
    })
    manifest.to_csv(tab_dir / "t04i_raw_sample_manifest.csv", index=False)

    print("\n[4/4] === KET QUA SO SANH ANH GOC ISIC 2019 vs ANH TIEN XU LY (E2 TTA-4) ===")
    print(cmp_df.to_string(index=False))
    print(f"Pair-level shift (Raw - Preprocessed):")
    print(f"  Delta P(MEL) = {np.mean(pr_raw[:, mel_idx] - pr_pre[:, mel_idx]):+.4f}")
    print(f"  Delta P(Mal) = {np.mean(pmal_raw - pmal_pre):+.4f}")
    print(f"  Flip Class   = {np.mean(pred_raw != pred_pre)*100:.2f}%")
    print(f"  Flip Refer P1= {np.mean(ref_raw != ref_pre)*100:.2f}%")


if __name__ == "__main__":
    main()
