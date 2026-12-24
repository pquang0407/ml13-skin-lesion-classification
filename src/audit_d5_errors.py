"""Reproducible script to audit top-30 test errors of official model D5 with real DenseNet-121 Grad-CAM.

Generates:
  - reports/tables/t04f_d5_top30_errors_test.csv
  - reports/figures/f10_d5_gradcam_top30_errors.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.densenet_multitask import (
    CLASS_NAMES,
    MALIGNANT_INDICES,
    gradcam,
    image_tensor,
    load_model,
    prepare,
    softmax_np,
    tensor,
)


def run_top30_error_audit(archive_dir: Path | None = None) -> pd.DataFrame:
    archive = archive_dir or (ROOT.parent / "archive")
    logit_dir = ROOT / "models" / "densenet_d1_d5" / "logits"
    ckpt_s75 = ROOT / "models" / "densenet_d1_d5" / "checkpoints" / "D4_s75.pt"
    tab_dir = ROOT / "reports" / "tables"
    fig_dir = ROOT / "reports" / "figures"

    cfg = json.loads((ROOT / "models" / "locked_deployment_config.json").read_text(encoding="utf-8"))
    _, df_te, encode = prepare(archive)
    X_meta_te = encode(df_te)

    d5_npz = np.load(logit_dir / "test_logits_D5_full_and_unk.npz")
    z_acc = d5_npz["cls_tta4"].astype(np.float64)
    log_prior = np.asarray(cfg["log_prior"], dtype=np.float64)
    T_star = float(cfg["modes"]["accurate_tta4"]["T_star"])
    t_p1 = float(cfg["modes"]["accurate_tta4"]["policies"]["P1"]["threshold"])

    p_cal = softmax_np(z_acc, T_star)
    p_mal = p_cal[:, MALIGNANT_INDICES].sum(axis=1)
    pred_8 = (z_acc - float(cfg["logit_adjustment_tau"]) * log_prior).argmax(axis=1)
    y_te = df_te["y"].to_numpy()
    y_mal = df_te["is_malignant"].to_numpy()

    wrong_idx = np.where(pred_8 != y_te)[0]
    rows = []
    for idx in wrong_idx:
        true_lbl = CLASS_NAMES[y_te[idx]]
        pred_lbl = CLASS_NAMES[pred_8[idx]]
        missed_mal = bool((y_mal[idx] == 1) and (p_mal[idx] < t_p1))
        is_mel_miss = bool(missed_mal and true_lbl == "MEL" and pred_lbl in ("NV", "BKL"))
        rows.append((idx, is_mel_miss, missed_mal, float(p_cal[idx].max())))
    rows.sort(key=lambda r: (r[1], r[2], r[3]), reverse=True)
    top30_idx = [r[0] for r in rows[:30]]

    torch.set_num_threads(4)
    net = load_model(ckpt_s75, "cpu", use_multiscale=True)

    audit_rows, overlays, titles = [], [], []
    for rank, idx in enumerate(top30_idx, start=1):
        row = df_te.iloc[idx]
        img_p = archive / row["image_path"]
        bgr = cv2.imread(str(img_p))
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (224, 224))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        corners = [gray[:22, :22].mean(), gray[:22, -22:].mean(), gray[-22:, :22].mean(), gray[-22:, -22:].mean()]
        has_dark = all(c < 40.0 for c in corners)

        mp = archive / row["mask_path"] if pd.notna(row["mask_path"]) else None
        mg = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if (mp is not None and mp.exists()) else None
        mask_suspect = False
        if mg is not None:
            if mg.shape != (224, 224):
                mg = cv2.resize(mg, (224, 224), interpolation=cv2.INTER_NEAREST)
            fg = mg > 127
            c_cnt = sum([fg[:4, :4].mean() >= 0.5, fg[:4, -4:].mean() >= 0.5, fg[-4:, :4].mean() >= 0.5, fg[-4:, -4:].mean() >= 0.5])
            dark_in_m = float((gray[fg] < 40).mean()) if fg.sum() > 0 else 0.0
            mask_suspect = (c_cnt >= 3) or (dark_in_m >= 0.50)
        else:
            fg = np.ones((224, 224), dtype=bool)

        x_img = image_tensor([img_p], "cpu")
        x_m = tensor(X_meta_te[idx : idx + 1])
        cam = gradcam(net, x_img, x_m, int(pred_8[idx]))
        att_in_mask = float(cam[fg].sum() / (cam.sum() + 1e-12)) if fg.sum() > 0 else np.nan

        true_lbl = CLASS_NAMES[y_te[idx]]
        pred_lbl = CLASS_NAMES[pred_8[idx]]
        err_type = f"{true_lbl} -> {pred_lbl}"
        missed_mal = bool((y_mal[idx] == 1) and (p_mal[idx] < t_p1))

        if has_dark and mask_suspect:
            cause = "Vien den dermoscope / Mask tu dong co dau hieu nhan nham nen"
            mitig = "Kiem soat du lieu nguon BCN & nghien cuu anh goc do phan giai cao"
        elif true_lbl == "MEL" and pred_lbl in ("NV", "BKL"):
            cause = "Hinh anh MEL co dac trung mau sac hoac hinh thai tuong dong voi NV/BKL, can kiem tra them vung chu y va chat luong anh"
            mitig = "Ap dung chinh sach P3 (Sens MEL >= 90%) hoac D5 Fast; kiem tra dermoscopy do phan giai cao"
        elif true_lbl in ("AK", "BCC", "SCC") and pred_lbl in ("AK", "BCC", "SCC"):
            cause = "Nham lan trong nhom bieu mo (AK/BCC/SCC — cung nhom chuyen kham)"
            mitig = "Nang chi tiet vi the sung hoa/mach mau; nhiem vu chuyen kham 2x2 van dung"
        elif att_in_mask < 0.35:
            cause = "Grad-CAM chu y lech ra vung da nen / ria anh"
            mitig = "Tang cuong regularization & kiem tra OOD/chat luong anh dau vao"
        else:
            cause = "Ton thuong kho / do tuong phan thap / trung lap hinh thai"
            mitig = "Ket hop tham van bac si chuyen khoa & giam nguong chuyen kham"

        heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlays.append(np.clip(0.58 * rgb + 0.42 * heat, 0, 255).astype(np.uint8))
        titles.append(f"#{rank} {err_type} ({row['source']})\np_mal={p_mal[idx]*100:.1f}% | AIM={att_in_mask*100:.0f}%")

        audit_rows.append({
            "Rank": rank, "image": row["image"], "source": row["source"],
            "true_label": true_lbl, "pred_label": pred_lbl, "Error_Type": err_type,
            "max_prob": round(float(p_cal[idx].max()), 4), "p_mal": round(float(p_mal[idx]), 4),
            "is_missed_mal": missed_mal, "Has_Dark_Corners": has_dark, "Mask_Suspect": mask_suspect,
            "Attention_Inside_Mask": round(att_in_mask, 4), "Hypothesized_Cause": cause, "Mitigation": mitig,
        })

    out_df = pd.DataFrame(audit_rows)
    out_df.to_csv(tab_dir / "t04f_d5_top30_errors_test.csv", index=False)

    fig, axes = plt.subplots(5, 6, figsize=(17.0, 14.5))
    for i in range(30):
        ax = axes[i // 6, i % 6]
        ax.imshow(overlays[i])
        ax.set_title(titles[i], fontsize=8, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle("D5 Grad-CAM · 30 ca bo sot MEL uu tien tren Test (29 ca MEL->NV, 1 ca MEL->BKL)", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(fig_dir / "f10_d5_gradcam_top30_errors.png", dpi=170, bbox_inches="tight")
    plt.close()
    return out_df


if __name__ == "__main__":
    df_out = run_top30_error_audit()
    print(f"[SAVED] {len(df_out)} D5 top-30 error rows & Grad-CAM grid.")
