"""DenseNet ML13. Inference reuses image features for missing metadata."""

from pathlib import Path
import hashlib
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models

CLASS_NAMES = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
MALIGNANT_INDICES = [CLASS_TO_IDX[c] for c in ["AK", "BCC", "MEL", "SCC"]]
MEL_IDX = CLASS_TO_IDX["MEL"]


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_nll(logits: np.ndarray, y_true: np.ndarray, temperature: float = 1.0) -> float:
    probs = np.clip(softmax_np(logits, temperature=temperature), 1e-12, 1.0)
    return float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true])))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() > 0:
            ece += (m.sum() / len(y_true)) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


class DenseNetMultiScaleMultiTask(nn.Module):
    """DenseNet-121 + optional Multi-Scale Feature Fusion (DB2+DB3+DB4 -> 384)
    + optional Metadata MLP (with Modality Dropout) + optional Multi-Task Binary Referral Head.
    """

    def __init__(
        self,
        meta_dim=14,
        num_classes=8,
        use_metadata=False,
        use_multiscale=False,
        use_multitask=False,
        modality_dropout_p=0.25,
        unk_meta_vec=None,
        pretrained=True,
    ):
        super().__init__()
        self.use_metadata = use_metadata
        self.use_multiscale = use_multiscale
        self.use_multitask = use_multitask
        self.modality_dropout_p = float(modality_dropout_p)
        self.register_buffer(
            "unk_meta_vec",
            unk_meta_vec.clone().float() if unk_meta_vec is not None else torch.zeros(meta_dim),
        )

        w = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.densenet121(weights=w)
        self.features = (
            base.features
        )  # conv0..denseblock1..transition1..denseblock2(512)..denseblock3(1024)..denseblock4(1024)..norm5

        if use_multiscale:
            # DenseNet-121 exact channel dims: DB2=512, DB3=1024, DB4+norm5=1024 -> project each to 128 -> 384-dim
            self.proj2 = nn.Sequential(nn.Linear(512, 128), nn.BatchNorm1d(128), nn.SiLU())
            self.proj3 = nn.Sequential(nn.Linear(1024, 128), nn.BatchNorm1d(128), nn.SiLU())
            self.proj4 = nn.Sequential(nn.Linear(1024, 128), nn.BatchNorm1d(128), nn.SiLU())
            img_dim = 384
        else:
            img_dim = 1024

        if use_metadata:
            self.meta_mlp = nn.Sequential(
                nn.Linear(meta_dim, 64),
                nn.BatchNorm1d(64),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(64, 32),
                nn.SiLU(),
            )
            fused_dim = img_dim + 32
        else:
            self.meta_mlp = None
            fused_dim = img_dim

        self.shared_fc = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(fused_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.cls_head = nn.Linear(256, num_classes)
        self.risk_head = nn.Linear(256, 1) if use_multitask else None

    def set_backbone_trainable(self, trainable: bool):
        for p in self.features.parameters():
            p.requires_grad = trainable

    def _extract_img_features(self, x):
        f = self.features
        x = f.conv0(x)
        x = f.norm0(x)
        x = f.relu0(x)
        x = f.pool0(x)
        x = f.denseblock1(x)
        x = f.transition1(x)
        x2 = f.denseblock2(x)
        x = f.transition2(x2)
        x3 = f.denseblock3(x)
        x = f.transition3(x3)
        x4 = F.relu(f.norm5(f.denseblock4(x)), inplace=True)

        if not self.use_multiscale:
            return F.adaptive_avg_pool2d(x4, (1, 1)).flatten(1)  # (B, 1024)

        p2 = self.proj2(F.adaptive_avg_pool2d(F.relu(x2), (1, 1)).flatten(1))
        p3 = self.proj3(F.adaptive_avg_pool2d(F.relu(x3), (1, 1)).flatten(1))
        p4 = self.proj4(F.adaptive_avg_pool2d(x4, (1, 1)).flatten(1))
        return torch.cat([p2, p3, p4], dim=1)  # (B, 384)

    def forward(self, x_img, x_meta=None):
        f_img = self._extract_img_features(x_img)
        if self.use_metadata:
            if self.training and self.modality_dropout_p > 0.0:
                drop = torch.rand(x_meta.size(0), 1, device=x_meta.device) < self.modality_dropout_p
                x_meta = torch.where(drop, self.unk_meta_vec.unsqueeze(0).expand_as(x_meta), x_meta)
            f_meta = self.meta_mlp(x_meta)
            fused = torch.cat([f_img, f_meta], dim=1)
        else:
            fused = f_img

        h = self.shared_fc(fused)
        logits_cls = self.cls_head(h)
        logits_risk = self.risk_head(h).squeeze(1) if self.use_multitask else None
        return logits_cls, logits_risk


def prepare(root):
    ARCHIVE_DIR = Path(root)
    df = pd.read_csv(ARCHIVE_DIR / "labels.csv")

    def _get_source(lid):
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
    df["y"] = df["label"].map(CLASS_TO_IDX).astype(int)
    df["is_malignant"] = df["y"].isin(MALIGNANT_INDICES).astype(int)

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    assert len(set(df_tr["lesion_id"].dropna()) & set(df_va["lesion_id"].dropna())) == 0

    # Portable Metadata Encoder (14 chieu, chi fit tren Train)
    age_med = float(df_tr["age_approx"].median())
    age_filled = df_tr["age_approx"].fillna(age_med).to_numpy(dtype=np.float64)
    age_mean, age_std = float(age_filled.mean()), float(age_filled.std(ddof=0))
    sex_cats = sorted(df_tr["sex"].fillna("Unknown").astype(str).unique().tolist())
    site_cats = sorted(df_tr["anatom_site_general"].fillna("Unknown").astype(str).unique().tolist())

    def encode_meta_df(sub_df):
        dim = 2 + len(sex_cats) + len(site_cats)
        out = np.zeros((len(sub_df), dim), dtype=np.float32)
        s2i = {c: i for i, c in enumerate(sex_cats)}
        st2i = {c: i for i, c in enumerate(site_cats)}
        ages = sub_df["age_approx"].to_numpy()
        sexes = sub_df["sex"].fillna("Unknown").astype(str).to_numpy()
        sites = sub_df["anatom_site_general"].fillna("Unknown").astype(str).to_numpy()
        for i in range(len(sub_df)):
            miss = 1.0 if pd.isna(ages[i]) else 0.0
            aval = age_med if miss == 1.0 else float(ages[i])
            out[i, 0] = (aval - age_mean) / age_std
            out[i, 1] = miss
            if sexes[i] in s2i:
                out[i, 2 + s2i[sexes[i]]] = 1.0
            if sites[i] in st2i:
                out[i, 2 + len(sex_cats) + st2i[sites[i]]] = 1.0
        return out

    df_te = df[df.split == "test"].reset_index(drop=True)
    groups = [set(d.lesion_id.dropna()) for d in (df_tr, df_va, df_te)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert (len(df_tr), len(df_va), len(df_te)) == (20308, 2448, 2575)
    assert df.image.is_unique
    return df_va, df_te, encode_meta_df


def load_model(ckpt, device, use_multiscale=True):
    net = DenseNetMultiScaleMultiTask(
        use_metadata=True, use_multiscale=use_multiscale, use_multitask=True, pretrained=False
    )
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return net.eval().to(device, memory_format=torch.channels_last)


def load_d5_ensemble(ckpt_paths, device):
    """Nap 3 checkpoint cua D4 (seed 75, 42, 123) de tao mo hinh chinh thuc D5."""
    return [load_model(p, device, use_multiscale=True) for p in ckpt_paths]


def parameter_breakdown(net: DenseNetMultiScaleMultiTask) -> dict[str, int]:
    """Phan ra chinh xac so tham so tung khoi cau truc (khong dem trung, bo qua buffer)."""
    p_bb = sum(p.numel() for p in net.features.parameters())
    p_ms = 0
    if net.use_multiscale:
        p_ms = (
            sum(p.numel() for p in net.proj2.parameters())
            + sum(p.numel() for p in net.proj3.parameters())
            + sum(p.numel() for p in net.proj4.parameters())
        )
    p_meta = sum(p.numel() for p in net.meta_mlp.parameters()) if net.meta_mlp is not None else 0
    p_shared = sum(p.numel() for p in net.shared_fc.parameters())
    p_cls = sum(p.numel() for p in net.cls_head.parameters())
    p_risk = sum(p.numel() for p in net.risk_head.parameters()) if net.risk_head is not None else 0
    p_total = sum(p.numel() for p in net.parameters())
    assert p_bb + p_ms + p_meta + p_shared + p_cls + p_risk == p_total
    return {
        "Backbone (DenseNet-121)": p_bb,
        "Multi-Scale Proj (DB2/3/4)": p_ms,
        "Metadata MLP (14->64->32)": p_meta,
        "Shared FC (256)": p_shared,
        "Cls Head (8 lop)": p_cls,
        "Risk Head (1 logit)": p_risk,
        "Tong tham so": p_total,
    }


def tensor(a):
    return torch.frombuffer(bytearray(a.tobytes()), dtype=torch.float32).reshape(a.shape)


def image_tensor(paths, device):
    images = [cv2.resize(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), (224, 224)) for p in paths]
    x = tensor(np.stack(images).astype(np.float32)).to(device) / 255
    return ((x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])).permute(
        0, 3, 1, 2
    )


@torch.inference_mode()
def infer(net, paths, meta, device, batch=16):
    outputs = []
    for i in range(0, len(paths), batch):
        x = image_tensor(paths[i : i + batch], device)
        m = tensor(meta[i : i + batch]).to(device)
        pair = net.meta_mlp(torch.cat([m, net.unk_meta_vec.expand_as(m)]))
        views = []
        for dims in ((), (3,), (2,), (2, 3)):
            f = net._extract_img_features(x.flip(dims) if dims else x)
            h = net.shared_fc(torch.cat([f.repeat(2, 1), pair], 1))
            views.append(torch.cat([net.cls_head(h), net.risk_head(h)], 1))
        outputs.append(torch.stack(views).mean(0).view(2, len(m), 9).cpu())
        if i % 320 == 0:
            print(i, len(paths), flush=True)
    return np.array(torch.cat(outputs, 1).tolist())


def run(root, ckpt, cache):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    net = load_model(ckpt, device)
    va, te, encode = prepare(root)
    print(device, sum(p.numel() for p in net.parameters()), flush=True)
    cache.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256(ckpt.read_bytes() + (root / "labels.csv").read_bytes()).hexdigest()
    for name, d in [("val", va), ("test", te)]:
        dest = cache / (name + "_D8.npz")
        if dest.exists():
            with np.load(dest) as z:
                if str(z["digest"]) == digest and np.array_equal(z["ids"], d.image):
                    continue
        scores = infer(net, [root / p for p in d.image_path], encode(d), device)
        np.savez_compressed(dest, scores=scores, ids=d.image.to_numpy(dtype=str), digest=digest)
    return net, va, te, encode


def gradcam(net, x, meta, target):
    """Class CAM on unflipped view, post-norm5 (supports both Single-Scale D1/D2 and Multi-Scale D3/D4/D5)."""
    f = net.features
    with torch.no_grad():
        h = f.pool0(f.relu0(f.norm0(f.conv0(x))))
        h = f.transition1(f.denseblock1(h))
        x2 = f.denseblock2(h)
        x3 = f.denseblock3(f.transition2(x2))
        x4 = F.relu(f.norm5(f.denseblock4(f.transition3(x3))), inplace=True)
        encoded = net.meta_mlp(meta) if net.use_metadata else None
        if net.use_multiscale:
            p2 = net.proj2(F.adaptive_avg_pool2d(F.relu(x2), (1, 1)).flatten(1))
            p3 = net.proj3(F.adaptive_avg_pool2d(F.relu(x3), (1, 1)).flatten(1))
    with torch.enable_grad():
        fmap = x4.detach().requires_grad_()
        if net.use_multiscale:
            p4 = net.proj4(F.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1))
            f_img = torch.cat([p2, p3, p4], dim=1)
        else:
            f_img = fmap.mean((2, 3))
        z = torch.cat([f_img, encoded], 1) if encoded is not None else f_img
        score = net.cls_head(net.shared_fc(z))[0, int(target)]
        (grad,) = torch.autograd.grad(score, fmap)
        cam = (grad.mean((2, 3), keepdim=True) * fmap).sum(1, keepdim=True).relu()
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        return np.array((cam / cam.max().clamp_min(1e-12)).detach().cpu().tolist(), dtype=np.float32)


if __name__ == "__main__":
    folder = Path("models/v4_densenet_private")
    run(Path("../archive"), folder / "checkpoints/D8_densenet121_mt_maskcrop.pt", folder / "cpu_eval")
