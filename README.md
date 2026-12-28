# ML13 — Phân loại tổn thương da liễu và sàng lọc nguy cơ ác tính (ISIC 2019 Original)

**Nhóm thực hiện:** Nguyễn Văn Phú Quang (`2451267575`) & Lê Quang Huy (`2451267572`) — Lớp `S27-66TTNT`, Trường Đại học Thủy Lợi (Phân hiệu).  
**Giảng viên hướng dẫn:** Vũ Thị Hạnh.  
**Bộ dữ liệu chính thức:** **ISIC 2019 Challenge Original** (`25.331` ảnh Official Training 8 lớp + `8.238` ảnh Official Test 9 lớp giữ độc lập cho đánh giá cuối cùng).

> *Lưu ý lịch sử phiên bản:* Phiên bản thử nghiệm ban đầu trên bộ Kaggle `224×224` (`D1–D5`) đã được lưu trữ cố định tại Git tag `legacy-kaggle-224-v5`. Nhánh `main` hiện duy trì duy nhất phiên bản nghiên cứu chính thức trên **ISIC 2019 Original**.

---

## 1. Cấu trúc Repository

```text
ml13-skin-lesion-classification/
├── README.md
├── PROCESS.md
├── requirements-ml13.txt
├── notebooks/
│   ├── 01_EDA.ipynb                     # EDA chuyên sâu 20 mục, chống rò rỉ 3 cấp độ & chia 5-fold
│   ├── 02_Preprocessing.ipynb           # Tiền xử lý đối chứng (18 mục, 19 hình, 14 artifacts, 16/16 PASS)
│   ├── 03_Baseline_Resolution.ipynb     # Giai đoạn 1 (A1–A7): DenseNet-121 224/320/384, Bootstrap, Lỗi & Latency
│   ├── 04_Loss_Calibration.ipynb        # Giai đoạn B–C (B0–B4, C0–C5, C6–C13): Loss, LS, LA, TTA-4 & ECE
│   └── 05_Augmentation.ipynb            # Giai đoạn D (D0–D6): Augmentation, Reflect Padding & Dual Checkpoints
├── src/
│   ├── image_preprocessing.py           # Đọc RGB, R0/R1/R2, 5 phép nội suy, FOV, Hair, Color Constancy, Norm
│   ├── augmentations.py                 # AUG0–AUG4, RandomRotate90, RandomVignette, sửa lỗi fallback RRC
│   ├── metadata_preprocessing.py        # MetadataEncoder 14 chiều (fit trên Train), Modality Dropout & Stress Test
│   ├── dataset.py                       # ISIC2019OriginalDataset (train/val/inference), Class Weights & Samplers
│   └── data_validation.py               # Kiểm định toàn vẹn split & batch tensor
├── data/
│   ├── download_data.py                 # Tải chính thức ISIC 2019 Original từ Amazon S3
│   └── splits_orig/                     # Bộ chia chuẩn 5-fold StratifiedGroupKFold (0 rò rỉ SHA-256/lesion)
├── artifacts/preprocessing/             # 14 artifacts khóa chuẩn (manifest, encoder joblib, weights, priors)
├── reports/
│   ├── figures/ & tables/               # Bảng số liệu & biểu đồ EDA + Preprocessing
│   ├── stage1_A0_A3/                    # Kết quả Giai đoạn 1 (A1–A7)
│   └── stageBC/                         # Kết quả Giai đoạn B–C (B0–B4, C0–C5, C6–C13)
├── docs/                                # Tài liệu báo cáo & slide trình bày
├── app/                                 # Ứng dụng demo Streamlit
└── tests/                               # Unit test tự động (pytest)
```

---

## 2. Tóm tắt kết quả thực nghiệm hiện tại (Validation Fold 3 = `5.061` ảnh, Single-view)

Toàn bộ kết quả dưới đây sử dụng cùng tập chia chống rò rỉ (`Train = 20.266`, `Val = 5.061`, đã loại `4` ảnh trùng `SHA-256` mâu thuẫn nhãn `MEL`/`NV`), backbone **DenseNet-121 Image-only**, `AUG1`, `SEED = 75`.

### 2.1. Giai đoạn 1 — Baseline & Độ phân giải (`03_Baseline_Resolution.ipynb`)

| Run | Kích thước | Batch | BalAcc | Macro-F1 | MalAUC | Spec@90 | BCN BalAcc | HAM BalAcc | Latency GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_Orig_224` | `224` | `32` | `59,70%` | `59,13%` | `91,12%` | `72,56%` | `49,83%` | `67,34%` | `21,17 ms` |
| `A2_Orig_320` | `320` | `32` | `62,05%` | `59,89%` | `91,13%` | `74,20%` | `52,71%` | `68,77%` | `20,49 ms` |
| `A4_Orig_320_BS24` | `320` | `24` | `62,40%` | `61,02%` | `91,58%` | `73,82%` | `49,95%` | `75,52%` | `20,49 ms` |
| **`A3_Orig_384` (Baseline)** | **`384`** | **`24`** | **`64,31%`** | **`63,83%`** | **`92,02%`** | **`75,66%`** | **`53,75%`** | `73,56%` | **`20,97 ms`** |

- Paired Group Bootstrap (`3.000` lần): `A3 − A1 = +4,60` điểm (95% CI `[+1,58; +7,99]`, có ý nghĩa); `A3 − A4 = +1,91` điểm (95% CI `[-1,39; +5,27]`).

### 2.2. Giai đoạn B & C — Hậu xử lý Logits, Mất cân bằng lớp & Hiệu chỉnh (`04_Loss_Calibration.ipynb`)

| Run | Loss + Label Smoothing | Raw BalAcc | Raw Macro-F1 | LA ($\tau$ cân bằng) | **LA BalAcc** | **LA Macro-F1** | **BCN BalAcc** | **HAM BalAcc** | ECE sau TS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_CE_LS0_A3` | CE (`LS=0`) | `64,31%` | **`63,83%`** | `0,40` | `66,68%` | **`63,70%`** | `56,78%` | `75,24%` | **`1,369%`** |
| `C1_CE_LS005` | CE (`LS=0,05`) | `61,94%` | `62,41%` | `0,60` | `66,21%` | `59,53%` | `55,19%` | **`77,12%`** | `3,362%` |
| **`C2_SqrtW_LS0`** | **Sqrt WCE (`LS=0`)** | `67,81%` | `62,85%` | **`0,10`** | **`68,45%`** | `62,60%` | **`60,68%`** | `75,36%` | `2,636%` |
| `C3_SqrtW_LS005` | Sqrt WCE (`LS=0,05`) | `66,23%` | `62,38%` | `0,10` | `67,80%` | `61,80%` | `60,35%` | `76,16%` | `2,240%` |
| `C4_InvW_LS005` | Inv WCE (`LS=0,05`) | **`69,12%`** | `61,44%` | `0,00` | **`69,12%`** | `61,44%` | `60,61%` | `75,42%` | `15,054%` |
| `C5_InvW_LS0` | Inv WCE (`LS=0`) | `68,55%` | `59,71%` | `0,00` | `68,55%` | `59,71%` | **`61,94%`** | `72,04%` | `1,995%` |
| **`C5_InvW_LS0` (TTA-4)** | **Inv WCE (`LS=0`, TTA-4)** | **`70,41%`** | `61,52%` | **`0,00`** | **`70,41%`** | `61,52%` | **`64,19%`** | `74,66%` | `2,197%` |

- **Điểm nhấn Giai đoạn C (`C6–C13`):**
  - `C2_SqrtW_LS0` (`LA tau=0,10`) được chốt làm **nền nghiên cứu chính** sang Notebook 05 (`BalAcc = 68,45%`, `Macro-F1 = 62,60%`, `Score = 65,53%`, `ECE sau TS = 2,636%`, `C2 Raw − C0 Raw = +3,51` điểm với 95% CI `[+0,28; +6,75]`).
  - `C5_InvW_LS0` (`TTA-4`) là **ứng viên thách thức** đạt `BalAcc = 70,41%` (`95% CI: [66,14%; 74,86%]`), `BCN = 64,19%`, `ECE sau TS = 2,197%`, vượt `C0 Single LA` (`+3,73`, 95% CI `[+0,20; +7,67]`) và vượt `C5 Single` (`+1,86`, 95% CI `[+0,20; +3,86]`), nhưng `MEL Recall` còn `53,36%` và `DF Precision` còn `19,78%` — sẽ được kiểm chứng kết hợp với Augmentation tốt nhất tại `D6`.
  - Việc bổ sung `C5` xác nhận nguyên nhân sụp đổ hiệu chuẩn của `C4` (`ECE = 15,054%`) xuất phát từ sự kết hợp đồng thời `Inverse WCE + Label Smoothing 0,05`.

---

## 3. Lộ trình tiếp theo
1. `05_Augmentation.ipynb` (Giai đoạn D, `D0–D6`): Đối chứng `RandomResizedCrop`, `ColorJitter` nhẹ, `Random Vignette`, `Reflect Padding` trên nền `C2_SqrtW_LS0`, kiểm chứng kết hợp với `C5` tại `D6`, lưu song song hai checkpoint (`best_balacc.pt` và `best_score.pt`).
2. `06_Proposed_Model.ipynb` (Giai đoạn E): Đóng góp kiến trúc riêng (**Multi-scale DenseNet-121 + Metadata 14 chiều + Modality Dropout + Multi-task Risk Head**) + kiểm chứng đa seed / 5-fold CV.
3. `07_Evaluation_XAI.ipynb`: Khóa cấu hình, đánh giá **Official Test** (Closed-set 8 lớp & Open-set 9 lớp `UNK`), Grad-CAM và cập nhật ứng dụng Streamlit.

---

## 4. Chạy kiểm thử tự động

```bash
pytest -q
```
