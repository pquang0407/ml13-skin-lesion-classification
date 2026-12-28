# -*- coding: utf-8 -*-
"""
Download script for official ISIC 2019 Challenge Original dataset from Amazon S3.
Usage:
    python data/download_data.py --out ../ISIC_2019_original
"""
from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

ISIC2019_URLS = {
    "ISIC_2019_Training_GroundTruth.csv": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_GroundTruth.csv",
    "ISIC_2019_Training_Metadata.csv": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Metadata.csv",
    "ISIC_2019_Training_Input.zip": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Input.zip",
    "ISIC_2019_Test_Metadata.csv": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Test_Metadata.csv",
    "ISIC_2019_Test_GroundTruth.csv": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Test_GroundTruth.csv",
    "ISIC_2019_Test_Input.zip": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Test_Input.zip",
}


def download_file(url: str, dest: Path):
    if dest.exists():
        print(f"[SKIP] Already exists: {dest.name}")
        return
    print(f"[DOWNLOADING] {dest.name} <- {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"[OK] Saved {dest} ({dest.stat().st_size / (1024**2):.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Download official ISIC 2019 Original dataset.")
    parser.add_argument("--out", type=Path, default=Path("../ISIC_2019_original"), help="Target directory")
    parser.add_argument("--include-test", action="store_true", help="Also download 8,238 Official Test images")
    parser.add_argument("--extract", action="store_true", help="Extract ZIP archives after downloading")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for fname, url in ISIC2019_URLS.items():
        if ("Test_Input" in fname) and not args.include_test:
            continue
        dest = args.out / fname
        download_file(url, dest)
        if args.extract and fname.endswith(".zip"):
            print(f"[EXTRACTING] {dest.name} -> {args.out}")
            with zipfile.ZipFile(dest, "r") as zf:
                zf.extractall(args.out)


if __name__ == "__main__":
    main()
