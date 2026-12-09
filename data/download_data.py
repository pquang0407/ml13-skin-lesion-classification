"""
Script tai bo du lieu ISIC 2019 Preprocessed, Leakage-Free Split tu Kaggle.
Khong day du lieu anh len Git.
"""
import os
import shutil
import argparse


def main():
    parser = argparse.ArgumentParser(description="Tai dataset ML13 tu Kaggle")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="data/raw/isic2019",
        help="Thu muc dich luu dataset"
    )
    args = parser.parse_args()

    try:
        import kagglehub
    except ImportError:
        raise SystemExit("Chua cai kagglehub. Chay: pip install kagglehub")

    print("Dang tai dataset: sudarsan007r/isic-2019-preprocessed-leakage-free-split ...")
    cached_path = kagglehub.dataset_download(
        "sudarsan007r/isic-2019-preprocessed-leakage-free-split"
    )
    print(f"Da tai xong tai cache: {cached_path}")

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Ban co the tro --data_dir thang toi '{cached_path}' hoac copy sang '{args.out_dir}'.")


if __name__ == "__main__":
    main()
