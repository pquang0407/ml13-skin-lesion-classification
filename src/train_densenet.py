"""Full reproducible 2-stage PyTorch training engine for ML13 DenseNet-121 models (D1 -> D5).

Supports all 5 official configurations:
  - D1: DenseNet-121 + Metadata MLP + Multi-Task (Weighted CE + 0.3 * BCE)
  - D2: D1 + Mask-Aware Crop (keep >= 90% lesion mask during Train)
  - D3: D2 + Multi-Scale Feature Fusion (DB2 + DB3 + DB4 -> 384)
  - D4: D3 + Label Smoothing 0.05 (complete single model)
  - D5: 3-Seed Homogeneous Ensemble of D4 (seeds 75, 42, 123) + Logit Adjustment (tau = 0.20)
"""
from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.densenet_multitask import (
    CLASS_NAMES,
    MALIGNANT_INDICES,
    DenseNetMultiScaleMultiTask,
    softmax_np,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _np_to_tensor(arr: np.ndarray) -> torch.Tensor:
    arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    try:
        return torch.from_numpy(arr32)
    except RuntimeError:
        return torch.tensor(arr32.tolist(), dtype=torch.float32)


def _tensor_to_np(t: torch.Tensor) -> np.ndarray:
    t_cpu = t.detach().cpu()
    try:
        return t_cpu.numpy()
    except RuntimeError:
        return np.asarray(t_cpu.tolist(), dtype=np.float32)


def seed_everything(seed: int = 75) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mask_aware_random_crop(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    scale: tuple[float, float] = (0.88, 1.0),
    min_keep: float = 0.90,
    max_tries: int = 10,
) -> np.ndarray:
    """Random crop keeping >= min_keep of the foreground mask area (Train only)."""
    h, w = rgb.shape[:2]
    fg = (mask > 127) if (mask is not None and mask.shape[:2] == (h, w)) else None
    fg_sum = float(fg.sum()) if fg is not None else 0.0
    if fg is None or fg_sum < 0.01 * h * w:
        s = np.random.uniform(scale[0], scale[1])
        ch = max(32, int(round(h * math.sqrt(s))))
        cw = max(32, int(round(w * math.sqrt(s))))
        y0 = np.random.randint(0, max(1, h - ch + 1))
        x0 = np.random.randint(0, max(1, w - cw + 1))
        return cv2.resize(rgb[y0 : y0 + ch, x0 : x0 + cw], (224, 224), interpolation=cv2.INTER_LINEAR)

    for _ in range(max_tries):
        s = np.random.uniform(scale[0], scale[1])
        ch = max(32, int(round(h * math.sqrt(s))))
        cw = max(32, int(round(w * math.sqrt(s))))
        y0 = np.random.randint(0, max(1, h - ch + 1))
        x0 = np.random.randint(0, max(1, w - cw + 1))
        if float(fg[y0 : y0 + ch, x0 : x0 + cw].sum()) / fg_sum >= min_keep:
            return cv2.resize(rgb[y0 : y0 + ch, x0 : x0 + cw], (224, 224), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)


class SkinMTDataset(Dataset):
    """ISIC 2019 multimodal dataset for DenseNet-121 D1 -> D5."""

    def __init__(
        self,
        sub_df: pd.DataFrame,
        x_meta: np.ndarray,
        archive_dir: Path,
        is_train: bool = True,
        use_mask_crop: bool = False,
    ):
        self.img_paths = [archive_dir / p for p in sub_df["image_path"].tolist()]
        self.mask_paths = [(archive_dir / p if pd.notna(p) else None) for p in sub_df["mask_path"].tolist()]
        self.y_cls = sub_df["y"].to_numpy(dtype=np.int64)
        self.y_mal = sub_df["is_malignant"].to_numpy(dtype=np.float32)
        self.x_meta = x_meta.astype(np.float32)
        self.is_train = is_train
        self.use_mask_crop = use_mask_crop
        self.std_crop = transforms.RandomResizedCrop(224, scale=(0.82, 1.0))

    @staticmethod
    def _safe_color_jitter(pil_img: Image.Image) -> Image.Image:
        """NumPy 1.x & 2.x safe brightness/contrast/saturation jitter."""
        pil_img = ImageEnhance.Brightness(pil_img).enhance(random.uniform(0.88, 1.12))
        pil_img = ImageEnhance.Contrast(pil_img).enhance(random.uniform(0.88, 1.12))
        pil_img = ImageEnhance.Color(pil_img).enhance(random.uniform(0.90, 1.10))
        return pil_img

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        bgr = cv2.imread(str(self.img_paths[idx]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.is_train:
            if self.use_mask_crop:
                mp = self.mask_paths[idx]
                mg = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if (mp is not None and mp.exists()) else None
                pil = Image.fromarray(mask_aware_random_crop(rgb, mg))
            else:
                pil = self.std_crop(Image.fromarray(rgb))
            k = random.randint(0, 3)
            if k > 0:
                pil = pil.rotate(90 * k)
            if random.random() < 0.5:
                pil = pil.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                pil = pil.transpose(Image.FLIP_TOP_BOTTOM)
            pil = self._safe_color_jitter(pil)
            arr = np.asarray(pil, dtype=np.float32) / 255.0
        else:
            arr = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        x_img = _np_to_tensor(np.transpose(arr, (2, 0, 1)))
        return x_img, _np_to_tensor(self.x_meta[idx]), int(self.y_cls[idx]), float(self.y_mal[idx])


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device, use_tta4: bool = False):
    model.eval()
    cls_list, risk_list = [], []
    use_amp = device.type == "cuda"
    for x_img, x_meta, _, _ in loader:
        x_img, x_meta = x_img.to(device), x_meta.to(device)
        views = [x_img, x_img.flip(3), x_img.flip(2), x_img.flip(2, 3)] if use_tta4 else [x_img]
        v_cls, v_risk = [], []
        with torch.amp.autocast("cuda", enabled=use_amp):
            for v in views:
                lc, lr = model(v, x_meta)
                v_cls.append(lc)
                if lr is not None:
                    v_risk.append(lr)
        cls_list.append(_tensor_to_np(torch.stack(v_cls).mean(0).float()))
        if v_risk:
            risk_list.append(_tensor_to_np(torch.stack(v_risk).mean(0).float()))
    return np.concatenate(cls_list, axis=0), (np.concatenate(risk_list, axis=0) if risk_list else None)


def run_densenet_experiment(
    run_id: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    x_meta_train: np.ndarray,
    x_meta_val: np.ndarray,
    unk_meta_vec: torch.Tensor,
    archive_dir: Path,
    out_dir: Path,
    use_multiscale: bool = True,
    use_mask_crop: bool = True,
    label_smoothing: float = 0.05,
    lambda_risk: float = 0.3,
    modality_dropout_p: float = 0.25,
    batch_size: int = 32,
    s1_epochs: int = 3,
    s2_epochs: int = 20,
    lr_backbone: float = 5e-5,
    lr_head: float = 3e-4,
    weight_decay: float = 0.02,
    patience: int = 6,
    seed: int = 75,
) -> dict:
    """Two-stage training with AdamW, CosineAnnealingLR, Early Stopping and Auto-Resume."""
    ckpt_dir = out_dir / "checkpoints"
    logit_dir = out_dir / "logits"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logit_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / f"{run_id}.pt"
    logit_path = logit_dir / f"val_logits_{run_id}.npz"
    if ckpt_path.exists() and logit_path.exists():
        sv = np.load(logit_path)
        return {"run_id": run_id, "resumed": True, "best_ep": int(sv["best_ep"]), "train_min": float(sv["train_min"])}

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    t0 = time.time()

    ds_tr = SkinMTDataset(train_df, x_meta_train, archive_dir, is_train=True, use_mask_crop=use_mask_crop)
    ds_va = SkinMTDataset(val_df, x_meta_val, archive_dir, is_train=False, use_mask_crop=False)
    nw = 0 if os.name == "nt" else 2
    tr_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=True, drop_last=True)
    va_loader = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=nw, pin_memory=True)

    cls_counts = np.bincount(train_df["y"].to_numpy(), minlength=len(CLASS_NAMES)).astype(np.float64)
    w_cls = 1.0 / np.sqrt(np.clip(cls_counts, 1.0, None))
    w_cls = w_cls / w_cls.mean()
    crit_cls = nn.CrossEntropyLoss(
        weight=torch.tensor(w_cls, dtype=torch.float32, device=device),
        label_smoothing=label_smoothing,
    )
    crit_risk = nn.BCEWithLogitsLoss()

    model = DenseNetMultiScaleMultiTask(
        meta_dim=x_meta_train.shape[1],
        num_classes=len(CLASS_NAMES),
        use_metadata=True,
        use_multiscale=use_multiscale,
        use_multitask=True,
        modality_dropout_p=modality_dropout_p,
        unk_meta_vec=unk_meta_vec,
        pretrained=True,
    ).to(device)

    # Stage 1: freeze backbone, warm up metadata + fusion + heads
    model.set_backbone_trainable(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=weight_decay)
    scheduler = None
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    y_va = val_df["y"].to_numpy()
    y_va_mal = val_df["is_malignant"].to_numpy()
    best_ba, best_ep, no_imp = -1.0, 0, 0
    total_epochs = s1_epochs + s2_epochs

    for ep in range(1, total_epochs + 1):
        if ep == s1_epochs + 1:
            # Stage 2: unfreeze full network with differential learning rates
            model.set_backbone_trainable(True)
            bb_params = list(model.features.parameters())
            bb_ids = {id(p) for p in bb_params}
            head_params = [p for p in model.parameters() if id(p) not in bb_ids]
            optimizer = torch.optim.AdamW(
                [{"params": bb_params, "lr": lr_backbone}, {"params": head_params, "lr": lr_head}],
                weight_decay=weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=s2_epochs, eta_min=1e-6)

        model.train()
        loss_sum = 0.0
        for x_img, x_meta, y_c, y_m in tr_loader:
            x_img, x_meta = x_img.to(device), x_meta.to(device)
            y_c, y_m = y_c.to(device), y_m.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                lc, lr = model(x_img, x_meta)
                loss = crit_cls(lc, y_c) + lambda_risk * crit_risk(lr, y_m)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * x_img.size(0)
        if scheduler is not None:
            scheduler.step()

        lc_v, _ = predict_loader(model, va_loader, device, use_tta4=False)
        probs_v = softmax_np(lc_v)
        ba = float(balanced_accuracy_score(y_va, lc_v.argmax(1)))
        mf1 = float(f1_score(y_va, lc_v.argmax(1), average="macro", zero_division=0))
        mal_auc = float(roc_auc_score(y_va_mal, probs_v[:, MALIGNANT_INDICES].sum(axis=1)))
        stage = "S1" if ep <= s1_epochs else "S2"
        print(f"[{run_id}] Ep {ep:02d}/{total_epochs} ({stage}) | loss={loss_sum/len(ds_tr):.4f} | BalAcc={ba:.4f} | MacroF1={mf1:.4f} | MalAUC={mal_auc:.4f}")

        if ba > best_ba:
            best_ba, best_ep, no_imp = ba, ep, 0
            torch.save(model.state_dict(), ckpt_path)
        elif ep > s1_epochs:
            no_imp += 1
            if no_imp >= patience:
                print(f"[{run_id}] Early Stopping @ ep {ep} (Best BalAcc={best_ba:.4f} @ ep {best_ep})")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    lc_s, lr_s = predict_loader(model, va_loader, device, use_tta4=False)
    lc_t, lr_t = predict_loader(model, va_loader, device, use_tta4=True)
    train_min = round((time.time() - t0) / 60.0, 2)
    np.savez_compressed(
        logit_path,
        cls_single=lc_s.astype(np.float32),
        cls_tta4=lc_t.astype(np.float32),
        risk_single=lr_s.astype(np.float32),
        risk_tta4=lr_t.astype(np.float32),
        best_ep=int(best_ep),
        train_min=float(train_min),
    )
    return {"run_id": run_id, "resumed": False, "best_ep": best_ep, "train_min": train_min, "best_val_bal_acc": best_ba}
