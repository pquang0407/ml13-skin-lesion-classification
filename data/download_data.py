"""Script tai & dong bo bo du lieu ISIC 2019 Preprocessed, Leakage-Free Split tu Kaggle.
Khong day du lieu anh len Git.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Tai dataset ML13 tu Kaggle")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="../archive",
        help="Thu muc dich luu dataset (mac dinh ../archive khop voi README va cac notebook)",
    )
    parser.add_argument(
        "--no_copy",
        action="store_true",
        help="Chi tai vao cache KaggleHub ma khong copy sang --out_dir",
    )
    args = parser.parse_args()

    try:
        import kagglehub
    except ImportError:
        raise SystemExit("Chua cai kagglehub. Chay: pip install kagglehub")

    print("Dang tai dataset: sudarsan007r/isic-2019-preprocessed-leakage-free-split ...")
    cached_path = Path(
        kagglehub.dataset_download("sudarsan007r/isic-2019-preprocessed-leakage-free-split")
    )
    print(f"Da tai xong tai cache: {cached_path}")

    out_dir = Path(args.out_dir).resolve()
    if args.no_copy:
        print(f"[--no_copy] Ban co the tro --data_dir thang toi: {cached_path}")
        return

    if (out_dir / "labels.csv").exists():
        print(f"Dataset da ton tai san tai: {out_dir}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Dang dong bo du lieu tu cache sang: {out_dir} ...")
    shutil.copytree(cached_path, out_dir, dirs_exist_ok=True)
    print(f"[OK] Hoan tat! Kiem chung bang: python data/verify_dataset.py --data_dir \"{out_dir}\"")


if __name__ == "__main__":
    main()
