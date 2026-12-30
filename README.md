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
│   ├── 05_Augmentation.ipynb            # Giai đoạn D (D0–D6, D7–D13): Augmentation, Reflect Padding & Dual Checkpoints
│   ├── 06_Proposed_Model.ipynb          # Giai đoạn E (E0–E18): Multi-scale + Metadata 14D + Modality Dropout + Risk Head
│   ├── 07_Robustness_CrossValidation_Ensemble.ipynb # Giai đoạn F & G: Multi-seed (75/42/123), Ensemble & Grouped 5-Fold CV
│   └── 08_Official_Test_Final_Evaluation.ipynb      # Giai đoạn H (H0–H11): Official Test 8.238 ảnh, OOD UNK & Grad-CAM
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
│   ├── stageBC/                         # Kết quả Giai đoạn B–C (B0–B4, C0–C5, C6–C13)
│   ├── stageD/                          # Kết quả Giai đoạn D (D0–D6, D7–D13)
│   ├── stageE/                          # Kết quả Giai đoạn E (E0, E0b, E1–E5, E6–E18)
│   ├── stageF/                          # Kết quả Giai đoạn F (F0–F9: Multi-seed 75/42/123, Ensemble, Calibration & Latency)
│   ├── stageG/                          # Kết quả Giai đoạn G (Grouped 5-Fold CV khóa ep=7, OOF 25.327 ảnh & G1–G8)
│   └── stageH/                          # Kết quả Giai đoạn H (Official Test 8.238 ảnh, OOD UNK, Calibration & Grad-CAM)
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

### 2.3. Giai đoạn D — Tăng cường dữ liệu & Tổng quát hóa miền (`05_Augmentation.ipynb`)

| Run | Augmentation / Loss | Single LA BalAcc (`tau`) | TTA-4 Raw BalAcc | TTA-4 LA Score (`Bal/F1`) | BCN (`LA`) | HAM (`LA`) | Gap | ECE sau TS | MalAUC (TTA4) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D0_C2_AUG1` | `AUG1` / `Sqrt WCE` | `68,45%` (`0,10`) | `66,02%` | `65,58%` (`68,86/62,30`) | `60,68%` | `75,36%` | `14,68` | `2,636%` | `91,42%` |
| **`D1_AUG1_RRC`** | **`RRC` / `Sqrt WCE`** | **`70,69%`** (`0,40`) | **`69,53%`** | **`66,02%`** (`70,52/61,52`) | **`67,33%`** | `71,82%` | **`4,49`** | `1,808%` | `91,20%` |
| `D2_AUG1_Color` | `ColorJitter` / `Sqrt WCE` | `68,12%` (`0,20`) | `67,28%` | `63,97%` (`68,87/59,08`) | `61,01%` | **`76,26%`** | `15,24` | `2,072%` | `91,09%` |
| `D3_AUG1_RRC_Color` | `RRC + Color` / `Sqrt WCE` | `67,07%` (`0,00`) | `67,28%` | `64,46%` (`68,92/60,01`) | `61,68%` | `70,34%` | `8,66` | `2,948%` | `91,52%` |
| `D4_D3_Vignette` | `D3 + Vignette` / `Sqrt WCE` | `66,28%` (`0,00`) | `66,60%` | `63,63%` (`67,07/60,18`) | `61,19%` | `69,70%` | `8,51` | `2,263%` | `91,15%` |
| **`D5_D3_ReflectPad`** | **`D3 + ReflectPad` / `Sqrt WCE`** | `69,21%` (`0,55`) | `67,00%` | `65,27%` (`68,32/62,22`) | `64,23%` | `71,58%` | `7,35` | **`1,549%`** | **`91,83%`** |
| `D6_BestAug_C5Loss` | `D5` / `Inverse WCE` | `67,60%` (`0,05`) | `68,85%` | `63,87%` (`68,85/58,89`) | `62,74%` | `69,73%` | `6,99` | `2,471%` | `90,26%` |

- **Điểm nhấn Giai đoạn D (`D7–D13`):**
  - **`D1_AUG1_RRC`** đạt `MEL Recall = 67,59%` (`613/907`, TTA-4 LA `0,15`), vượt `+14,23` điểm so với `C5 TTA-4` (`53,36%`), đồng thời kéo Domain Gap `HAM − BCN` xuống `4,49` điểm (và ngay tại `tau = 0` đã giảm từ `15,56` của `D0` xuống `6,24`). Chốt làm nền huấn luyện cho Giai đoạn E (`06_Proposed_Model.ipynb`).
  - **`D5_D3_ReflectPad`** dẫn đầu Stage D về hiệu chuẩn (`ECE = 1,549%`, `NLL = 0,6547`) và sàng lọc nguy cơ (`MalAUC = 91,83%`, `Spec@90 = 74,45%`), nhưng chưa vượt `A3`/`C1` về sàng lọc — tạo cơ sở thực nghiệm trực tiếp cho nhánh **Multi-task Risk Head** ở Notebook 06.

### 2.4. Giai đoạn E — Kiến trúc đề xuất & Ablation Study (`06_Proposed_Model.ipynb`)

| Run | Kiến trúc | Single Raw (`Bal/F1`) | Single LA (`tau`) | TTA-4 LA (`tau`) | TTA-4 BalAcc | TTA-4 F1 | TTA-4 Score | MEL Rec | DF Prec | ECE sau TS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_D1_Baseline` | `D1` (`1024->8`) | `67,14 / 59,54` | `70,69%` (`0,40`) | `0,15` | `70,52%` | `61,52%` | `66,02%` | `67,59%` | `21,10%` | `1,808%` |
| `E0b_SharedHead` | `+ Shared FC 256` | `67,29 / 56,68` | `67,67%` (`0,05`) | `0,10` | `68,38%` | `57,12%` | `62,75%` | `60,09%` | `20,29%` | `1,354%` |
| `E1_MultiScale` | `+ Multi-scale 384D` | `64,85 / 61,98` | `66,19%` (`0,30`) | `0,15` | `65,30%` | `61,85%` | `63,57%` | **`72,55%`** | **`44,44%`** | `2,301%` |
| `E2_Metadata` | `+ Metadata 14D` | `66,21 / 58,40` | `66,69%` (`0,05`) | `0,10` | `67,38%` | `58,93%` | `63,16%` | `62,84%` | `27,59%` | `1,823%` |
| `E3_Meta_ModDrop` | `+ ModDrop 25%` | `67,99 / 59,88` | `67,99%` (`0,00`) | `0,40` | `69,31%` | `57,75%` | `63,53%` | `61,74%` | `21,13%` | `1,697%` |
| `E4_MS_Meta_ModDrop` | `MS + Meta + ModDrop` *(ep9 Score)* | `66,20 / 63,74` | `69,00%` (`0,45`) | `0,00` | `67,50%` | **`65,58%`** | `66,54%` | `70,12%` | **`58,33%`** | `2,288%` |
| **`E5_Proposed_Full`** | **`MS + Meta + ModDrop + Risk`** | **`70,27 / 62,13`** | **`71,60%`** (`0,25`) | **`0,00`** | `70,83%` | `63,03%` | **`66,93%`** | `69,24%` | `35,94%` | **`1,505%`** *(TTA4)* |
| `E17_NoMS_Meta_ModDrop_Risk` | `Bỏ Multi-scale` (`Meta + Risk`) | `67,11 / 62,75` | `69,28%` (`0,40`) | `0,30` | `68,09%` | `61,85%` | `64,97%` | **`73,54%`** | `23,94%` | — |
| `E18_MS_NoMeta_Risk` | `Bỏ Metadata` (`MS + Risk`) | `68,73 / 57,79` | `70,41%` (`0,20`) | `0,25` | **`71,95%`** | `58,06%` | `65,01%` | `56,56%` | `15,19%` | — |

- **Đóng góp đã kiểm chứng (`E6–E18`):**
  - **Modality Dropout (`25%`):** giảm mức suy giảm BalAcc khi thiếu `100%` metadata từ **`-13,19`** (`E2`) xuống **`-5,39`** (`E3`, giảm `59,14%` tương đối) và **`-4,80`** (`E5`, vẫn giữ `65,47%`).
  - **Multi-scale (`E5 − E17`):** đóng góp `+3,16` Single Raw BalAcc, `+2,74` TTA-4 BalAcc, `+1,96` Score, `+5,15` BCN và `+12,00` DF Precision.
  - **Metadata (`E5 − E18`):** đóng góp `+4,97` TTA-4 Macro-F1, `+12,68` MEL Recall (`+115` ca MEL), `+20,75` DF Precision và `+3,98` Spec@90.
  - **Multi-task Risk Head (`L_WCE + 0,3 * L_BCE`):** `E5 Risk Head (TTA-4)` đạt `MalAUC = 92,10%`, `Spec@90 = 76,98%` (`t* = 0,2132`), `Binary ECE = 2,280%` sau Platt Scaling (`1,644%` Single), đồng thời `E5` cân bằng cả `BCN = 65,81%` và `HAM = 72,28%` (`Gap = 6,48`, vượt trội `E4 BestScore` có `BCN = 56,37%`, `Gap = 17,33`).

### 2.5. Giai đoạn F — Độ ổn định đa Seed (`75, 42, 123`) & Ensemble (`07_Robustness_CrossValidation_Ensemble.ipynb`)

| Ensemble | Kiến trúc / Ckpt | Số model | TTA-4 LA BalAcc | Macro-F1 | Score | MEL Rec | DF Prec | BCN / HAM (`Gap`) | Risk AUC | Risk Spec@90 | Latency GPU | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F5_Ens_E5_BestBal` | `E5` / `BestBal` | `3` | `72,92%` | `65,23%` | `69,07%` | `64,94%` | `33,87%` | **`67,86 / 75,57`** (`7,71`) | `93,08%` | `79,54%` | `255,4 ms` | `161,5 MB` |
| **`F5b_Ens_E5_BestScore` (Chính)** | **`E5` / `BestScore`** | **`3`** | **`72,97%`** | `66,87%` | `69,92%` | `68,80%` | `35,09%` | `67,46 / 75,46` (`8,00`) | **`93,16%`** | **`80,90%`** | **`255,4 ms`** | **`161,5 MB`** |
| `F6b_Ens_E4_BestScore` | `E4` / `BestScore` | `3` | `72,09%` | **`67,38%`** | `69,74%` | `68,25%` | **`47,62%`** | `63,85 / 76,78` (`12,94`) | — *(Cls `93,30%`)* | — *(Cls `79,48%`)* | `255,4 ms` | `161,5 MB` |
| `F7_Ens_E4_plus_E5` | `E4 + E5` / `BestScore` | `6` | **`73,40%`** | `66,87%` | **`70,14%`** | **`70,23%`** | `35,71%` | `66,39 / 78,43` (`12,04`) | — *(Cls `93,46%`)* | — | `511,1 ms` | `290,2 MB` |

- **Điểm nhấn Giai đoạn F:**
  - Chốt **`F5b_Ens_E5_BestScore`** làm mô hình chính: đạt **`72,97%` BalAcc**, **`66,87%` Macro-F1**, **`Risk Head AUC = 93,16%`**, **`Spec@90 = 80,90%`**, `ECE = 1,695%` (8 lớp Raw, `T=1,0798`), `ECE = 2,227%` (sau LA `tau=0,20`), `Binary ECE = 1,529%` (Platt Scaling, `t* = 0,2671`); chỉ kém `F7` `0,43` điểm BalAcc (`95% CI: [-1,13; +2,27]`, không có ý nghĩa thống kê) trong khi giảm một nửa số model và latency.
  - Chứng minh chọn checkpoint theo **`Score = (BalAcc + Macro-F1)/2`** vượt trội `BestBal` trên cả `E5` (`Score = 66,47 ± 0,62` vs `65,02 ± 2,37`) và `E4` (`Macro-F1` tăng `+5,94` điểm).
  - Paired Bootstrap `F5b` vượt có ý nghĩa thống kê từng seed `E5_s42` (`+5,68`, `[+3,16; +8,15]`) và `E5_s123` (`+3,81`, `[+0,94; +6,87]`).

### 2.6. Giai đoạn G — Grouped 5-Fold Cross-Validation (`E5`, khóa cố định `ep = 7`, OOF `25.327` ảnh)

| Phạm vi đánh giá | Số ảnh | TTA-4 Raw BalAcc | TTA-4 LA `0,20` BalAcc | TTA-4 LA `0,20` F1 | BCN / HAM (`Gap`) | Risk Head AUC | Risk Head Spec@90 | OOF ECE sau hiệu chỉnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **4 Fold nội bộ (`0, 1, 2, 4`, loại Dev Fold 3)** | `20.266` | `64,08 ± 2,16%` | **`65,09 ± 1,87%`** | `61,18 ± 2,38%` | `59,35 / 69,52` (`10,18`) | **`93,15 ± 0,11%`** | **`78,70 ± 1,11%`** | — |
| **Cả 5 Fold (gồm Dev Fold 3)** | `25.327` | `65,43 ± 3,55%` | **`66,37 ± 3,29%`** | `61,20 ± 2,07%` | `60,95 / 69,99` (`9,04`) | **`92,94 ± 0,48%`** | **`78,36 ± 1,23%`** | — |
| **Overall OOF (`25.327` ảnh)** | `25.327` | `65,33%` | **`66,24%`** (`95% CI: 64,28–68,09%`) | `61,15%` | `60,45 / 69,91` (`9,46`) | **`92,75%`** *(Cls `92,37%`)* | **`77,89%`** *(Cls `76,12%`)* | **`1,006%`** *(8 lớp)* / **`0,718%`** *(Risk Platt)* |

- **Điểm nhấn `G1–G8`:**
  - `LA 0,20 − Raw = +0,91` điểm trên toàn bộ `25.327` ảnh OOF (`95% CI: [+0,46; +1,40]`, có ý nghĩa thống kê) và `+0,97` điểm trên 4 fold độc lập (`[+0,47; +1,51]`).
  - Trên OOF `25.327` ảnh, **Risk Head vượt Class-Sum** ở cả `MalAUC` (`92,75%` vs `92,37%`) và `Spec@90` (`77,89%` vs `76,12%`, `+1,77` điểm), đạt `Binary ECE = 0,718%` sau Platt Scaling.
  - Chẩn đoán `G8` xác nhận phân bố nguồn/metadata/nhóm tổn thương đồng đều giữa 5 fold; chênh lệch Fold 2 & Fold 4 so với Fold 3 đến chủ yếu từ biến động Recall lớp rất hiếm (`SCC` và `DF`).

### 2.7. Giai đoạn H — Đánh giá chính thức trên ISIC 2019 Official Test (`8.238` ảnh: `6.191` Known 8 lớp + `2.047` `UNK`)

Toàn bộ cấu hình, hệ số `tau`, tham số Calibration (`T*`, Platt `a, b`) và ngưỡng chuyển khám (`t*`) được **khóa bất biến trước khi mở kết quả Test** (`reports/stageH/H1_locked_test_config.json`).

| Mô hình (khóa trước Test) | Vai trò | Closed-set BalAcc (`6.191`) | Macro-F1 | Accuracy | MEL Recall | Score | MalAUC | Spec@90 (Oracle) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `D1_Baseline` (`tau=0,15`) | Baseline augmentation | `66,14%` | `61,37%` | `70,42%` | `72,19%` | `63,75%` | — | — |
| `E5_Single_s75` (`tau=0,00`) | Mô hình đơn đề xuất | `62,25%` | `59,46%` | `71,56%` | **`73,70%`** | `60,86%` | — | — |
| **`F5b_Primary_E5_3seed`** (`tau=0,20`) | **Mô hình chính đã khóa** | **`66,02%`** | `64,00%` | `74,03%` | `73,47%` | `65,01%` | `92,54%` *(Risk)* | **`77,97%`** *(Risk)* |
| **`F6b_E4_3seed`** (`tau=0,25`) | **Đối chứng phân loại tốt nhất** | `69,55%` | **`67,07%`** | **`74,88%`** | `69,56%` | **`68,31%`** | `92,40%` *(Cls)* | `77,79%` *(Cls)* |
| `F7_E4_plus_E5_6m` (`tau=0,40`) | Đối chứng ensemble lớn | **`69,56%`** | `66,09%` | `74,29%` | `71,36%` | `67,83%` | — | — |
| `G_E5_5Fold_Ensemble` (`tau=0,20`) | 5-Fold phủ 100% Train | `66,50%` | `65,36%` | `74,51%` | `72,49%` | `65,93%` | **`92,65%`** *(Risk)* | `77,28%` *(Risk)* |

- **Điểm nhấn Official Test (`H0–H11`):**
  - **Sàng lọc nguy cơ cao tại ngưỡng đã khóa:** `F5b Risk Head` (`t* = 0,2671`) đạt `Sens = 91,13%`, `Spec = 74,60%`, `MEL Sens = 85,61%` (so với `F5b Class-Sum`, Risk Head tăng `+2,30` điểm `Oracle Spec@90`); `G 5-Fold` (`t* = 0,2351`) đạt `Sens = 93,24%`, `MEL Sens = 88,77%`, `Spec = 70,00%`.
  - **Calibration độc lập (không fit lại trên Test):** `F5b Risk Head` giảm `Binary ECE` từ `3,340%` xuống **`1,249%`** (`-62,6%` tương đối, `NLL = 0,3461`); `F5b 8 lớp` giảm `ECE` từ `5,179%` xuống `3,725%` (Raw `T=1,0798`) và `3,506%` (LA `T=1,0715`).
  - **Phát hiện OOD (`2.047` ảnh `UNK`):** `Energy` đạt `AUROC = 78,96%`, `AUPRC = 50,60%`, `FPR@95TPR = 55,90%` (ghi nhận là nghiên cứu mở rộng OOD, chưa phải phân loại Open-set 9 lớp).

---

## 3. Bước hoàn thiện sản phẩm
1. Hoàn thiện báo cáo NCKH, slide bảo vệ và đối chiếu tài liệu khoa học có cùng giao thức đánh giá.
2. Cập nhật ứng dụng demo Streamlit sử dụng mô hình **`F5b`** (cùng chế độ đối chứng `F6b` / `E5 Fast`) và trực quan hóa Grad-CAM.

---

## 4. Chạy kiểm thử tự động

```bash
pytest -q
```
