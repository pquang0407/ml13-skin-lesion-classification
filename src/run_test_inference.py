"""Reproducible Test-set inference script for ML13 official model D5
(DenseNet-121 Multi-Scale Multi-Task 3-Seed Ensemble: D4_s75 + D4_s42 + D4_s123).

Runs Fast Mode (Single view, 3 forward/img), Accurate Mode (TTA-4, 12 forward/img),
and Missing-Metadata Stress Test (All_Unknown, TTA-4), saving compressed logits to
models/densenet_d1_d5/logits/test_logits_D5_full_and_unk.npz.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.densenet_multitask import image_tensor, load_model, prepare, tensor


@torch.inference_mode()
def infer_single_seed(net, paths, meta_full, device, batch_size=32):
    cls_single, cls_tta4, cls_unk_tta4, risk_tta4 = [], [], [], []
    for i in range(0, len(paths), batch_size):
        x = image_tensor(paths[i : i + batch_size], device)
        m = tensor(meta_full[i : i + batch_size]).to(device)
        m_unk = net.unk_meta_vec.unsqueeze(0).expand_as(m)

        lc0, _ = net(x, m)
        cls_single.append(lc0.cpu().numpy())

        views_c, views_r, views_u = [], [], []
        for dims in ((), (3,), (2,), (2, 3)):
            xv = x.flip(dims) if dims else x
            lc, lr = net(xv, m)
            lu, _ = net(xv, m_unk)
            views_c.append(lc)
            views_r.append(lr)
            views_u.append(lu)
        cls_tta4.append(torch.stack(views_c).mean(0).cpu().numpy())
        risk_tta4.append(torch.stack(views_r).mean(0).cpu().numpy())
        cls_unk_tta4.append(torch.stack(views_u).mean(0).cpu().numpy())

    return (
        np.concatenate(cls_single, axis=0),
        np.concatenate(cls_tta4, axis=0),
        np.concatenate(cls_unk_tta4, axis=0),
        np.concatenate(risk_tta4, axis=0),
    )


def main():
    parser = argparse.ArgumentParser(description="Run D5 (3-seed DenseNet-121) test inference.")
    parser.add_argument("--archive-dir", type=Path, default=ROOT.parent / "archive")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "models" / "densenet_d1_d5" / "checkpoints")
    parser.add_argument("--out-npz", type=Path, default=ROOT / "models" / "densenet_d1_d5" / "logits" / "test_logits_D5_full_and_unk.npz")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, df_te, encode = prepare(args.archive_dir)
    paths = [args.archive_dir / p for p in df_te["image_path"].tolist()]
    meta_full = encode(df_te)

    seed_files = ["D4_s75.pt", "D4_s42.pt", "D4_s123.pt"]
    t0 = time.time()
    zs_list, zt_list, zu_list, rt_list = [], [], [], []
    for fname in seed_files:
        ckpt_p = args.ckpt_dir / fname
        assert ckpt_p.exists(), f"Missing checkpoint: {ckpt_p}"
        print(f"[D5 TEST INFER] Loading {ckpt_p.name} on {device}...", flush=True)
        net = load_model(ckpt_p, device, use_multiscale=True)
        zs, zt, zu, rt = infer_single_seed(net, paths, meta_full, device, batch_size=args.batch_size)
        zs_list.append(zs)
        zt_list.append(zt)
        zu_list.append(zu)
        rt_list.append(rt)
        del net
        if device == "cuda":
            torch.cuda.empty_cache()

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        cls_single=np.mean(zs_list, axis=0).astype(np.float32),
        cls_tta4=np.mean(zt_list, axis=0).astype(np.float32),
        cls_unk_tta4=np.mean(zu_list, axis=0).astype(np.float32),
        risk_tta4=np.mean(rt_list, axis=0).astype(np.float32),
        cls_tta4_per_seed=np.stack(zt_list, axis=0).astype(np.float32),
    )
    print(f"[SAVED] {args.out_npz} ({(time.time() - t0)/60:.2f} min)")


if __name__ == "__main__":
    main()
