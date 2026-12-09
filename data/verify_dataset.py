"""
Script kiem chung du lieu ML13 (ISIC 2019 Preprocessed, Leakage-Free Split):
1. Kiem tra labels.csv va so luong dong / cot / gia tri thieu.
2. Thong ke phan bo 8 lop, phan bo theo split va theo nguon (HAM / BCN / MSK).
3. Kiem tra TU DONG: 0 lesion_id nao xuat hien o hai split khac nhau (chong ro ri).
"""
import os
import argparse
import pandas as pd


def find_labels_csv(data_dir):
    for root, _, files in os.walk(data_dir):
        if "labels.csv" in files:
            return os.path.join(root, "labels.csv")
    raise FileNotFoundError(f"Khong tim thay labels.csv trong: {data_dir}")


def extract_source(lesion_id):
    if pd.isna(lesion_id) or str(lesion_id).strip() == "":
        return "UNKNOWN"
    s = str(lesion_id).upper()
    for prefix in ("HAM", "BCN", "MSK"):
        if s.startswith(prefix):
            return prefix
    return "OTHER"


def main():
    parser = argparse.ArgumentParser(description="Kiem chung dataset ML13 & chong ro ri lesion_id")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/raw/isic2019",
        help="Duong dan toi thu muc chua dataset da giai nen"
    )
    args = parser.parse_args()

    csv_path = find_labels_csv(args.data_dir)
    print(f"Tim thay labels.csv tai: {csv_path}")
    df = pd.read_csv(csv_path)

    print(f"\n[1] KICH THUOC BANG: {df.shape[0]:,} dong x {df.shape[1]} cot")
    print("Cac cot:", list(df.columns))
    print("\nGia tri thieu theo cot:")
    print(df.isna().sum())

    if "split" in df.columns:
        print("\n[2] PHAN BO THEO SPLIT:")
        print(df["split"].value_counts())

    label_col = "label" if "label" in df.columns else df.columns[1]
    print(f"\n[3] PHAN BO 8 LOP ({label_col}):")
    counts = df[label_col].value_counts()
    pcts = (counts / len(df) * 100).round(2)
    print(pd.DataFrame({"So_anh": counts, "Ty_le_%": pcts}))

    if "lesion_id" in df.columns:
        df["source"] = df["lesion_id"].apply(extract_source)
        print("\n[4] PHAN BO THEO NGUON ANH (tien to lesion_id):")
        print(df["source"].value_counts())

        # Kiem tra ro ri lesion_id giua cac split
        print("\n[5] KIEM TRA RO RI THEO LESION_ID GIUA CAC SPLIT:")
        valid = df.dropna(subset=["lesion_id"]).copy()
        valid = valid[valid["lesion_id"].astype(str).str.strip() != ""]
        n_lesions = valid["lesion_id"].nunique()
        print(f"Tong so lesion_id duy nhat: {n_lesions:,} (so anh khong co lesion_id: {len(df) - len(valid):,})")

        if "split" in df.columns:
            splits = sorted(valid["split"].unique())
            sets = {sp: set(valid.loc[valid["split"] == sp, "lesion_id"]) for sp in splits}
            leak_found = False
            for i in range(len(splits)):
                for j in range(i + 1, len(splits)):
                    s1, s2 = splits[i], splits[j]
                    overlap = sets[s1].intersection(sets[s2])
                    print(f"  - Giao nhau {s1} vs {s2}: {len(overlap)} lesion_id")
                    if len(overlap) > 0:
                        leak_found = True
            if not leak_found:
                print("==> KET LUAN: AN TOAN 100% — Khong co lesion_id nao nam o 2 split!")
            else:
                print("==> CANH BAO: PHAT HIEN RO RI LESION_ID!")


if __name__ == "__main__":
    main()
