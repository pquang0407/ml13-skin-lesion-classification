# ML13 — Skin Lesion Classification with Clinical Referral Thresholds

**Phân loại tổn thương da từ ảnh soi da (Dermoscopy) và chọn ngưỡng chuyển khám chuyên khoa**

![Python](https://img.shields.io/badge/Python-3.10%2B-1D3557?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-ISIC%202019%20(25%2C331%20imgs)-0B7A75?style=flat-square)
![Split](https://img.shields.io/badge/Split-Leakage--Free%20by%20lesion__id-2A9D8F?style=flat-square)
![Milestone](https://img.shields.io/badge/Progress-Milestone%204%20Completed-0B7A75?style=flat-square)
![License](https://img.shields.io/badge/Data%20License-CC%20BY--NC%204.0-6C757D?style=flat-square)

---

## 1. Tổng quan dự án

Tại tuyến y tế cơ sở, việc phân biệt tổn thương da ác tính/tiền ung thư (**`MEL`, `BCC`, `SCC`, `AK`**) với tổn thương lành tính (**`NV`, `BKL`, `VASC`, `DF`**) bằng mắt thường có tỷ lệ nhầm lẫn cao. Dự án xây dựng một hệ thống phân loại ảnh soi da **đánh giá trung thực (không rò rỉ theo tổn thương)** và tích hợp **ngưỡng khuyến nghị chuyển khám chuyên khoa** dựa trên độ nhạy lâm sàng.

### Luồng xử lý tổng thể

```mermaid
flowchart LR
    A["Ảnh soi da 224x224<br/>+ Siêu dữ liệu (Tuổi, Giới, Vị trí)"] --> B["Chia không rò rỉ<br/>theo lesion_id"]
    B --> C["Tiền xử lý & Augmentation<br/>(Giảm đường tắt góc đen/màu)"]
    C --> D["Baseline & Fine-tune CNN<br/>(EfficientNet-B0, ResNet-50)"]
    D --> E["Hiệu chỉnh xác suất<br/>(Temperature Scaling trên Val)"]
    E --> F["Chọn ngưỡng chuyển khám<br/>(Sensitivity ác tính >= 0.90)"]
    F --> G["Đánh giá Test + Bootstrap 95% CI<br/>+ Grad-CAM & Demo App"]
```

---

## 2. Phát hiện cốt lõi từ EDA (Mốc 2 — `notebooks/01_eda_and_plan.ipynb`)

Toàn bộ phân tích tương quan nhãn và đặc trưng được thực hiện **chỉ trên tập `train` (`20,308` ảnh)** để giữ kín tập `test`.

| Hạng mục kiểm chứng | Số liệu thực tế | Hệ quả thiết kế mô hình & đánh giá |
| :--- | :--- | :--- |
| **Lệch lớp nghiêm trọng** | `NV` chiếm **`50.83%`** (`12,875` ảnh), gấp **`53.9` lần** `DF` (`239` ảnh, chỉ `22` ảnh `test`) và **`50.9` lần** `VASC` (`253` ảnh, `26` ảnh `test`). | Không dùng `Accuracy` làm chỉ số chính (đoán mù `NV` đã đạt `50.83%` nhưng `Balanced Acc = 12.50%`). Dùng **`Balanced Accuracy`**, **`Macro-F1`** và **Bootstrap 95% CI theo `lesion_id`**. |
| **Ảnh lặp & Chống rò rỉ** | **`5,059 / 11,847`** tổn thương (`42.70%`) có `>= 2` ảnh (tối đa `31` ảnh), chiếm **`64.98%`** dữ liệu. Kiểm tra giao nhau `lesion_id`: **`0`** trùng giữa `train/val/test`, **`0`** mâu thuẫn nhãn nội bộ. | Giữ nguyên bộ chia sẵn theo `lesion_id`. Kiểm tra sâu `dHash 64-bit` trên `2,084` ảnh `No_ID` phát hiện `0` ảnh trùng tuyệt đối và `7` ảnh (`1.68%`) rất gần trùng (`Hamming <= 4`), được ghi nhận minh bạch vào giới hạn dữ liệu. |
| **Missing theo nghiệp vụ (MNAR)** | `anatom_site_general` thiếu `10.39%` (nhóm thiếu có ác tính chỉ **`8.67%`** vs `40.41%`); `age_approx` (`skew = -0.19`, lưới `5` năm, chặn trần `85+`) thiếu `1.65%` (`72.3%` từ `No_ID`). | Không xóa dòng thiếu. Gán nhãn riêng **`"Unknown"`** cho `sex`/`anatom_site_general`; điền **`median = 55.0`** (chỉ fit trên `train`) kèm cờ nhị phân **`age_missing`** cho `age_approx`. |
| **Đường tắt nguồn ảnh (Shortcut)** | `palms/soles` có `MEL = 49.24%` nhưng **`95.08%`** đến từ **`BCN`** (`55.50%` ác tính vs `19.54%` ở `HAM`). `MSK` và `No_ID` có `0%` ở 5 lớp `AK/BCC/DF/SCC/VASC`. | Đánh giá riêng hiệu năng theo từng nguồn ảnh (`BCN`, `HAM`, `MSK`) ở giai đoạn đánh giá mô hình. |
| **Đường tắt thị giác (Dark Corners & t-SNE)** | **`41.0%`** ảnh `BCN` bị góc đen vignetting (`Do_sang_TB = 143.24`) so với **`0.0%`** ở `HAM` (`163.90`) và `MSK` (`156.89`). `5-NN` trên embedding `MobileNetV3-Small` đoán nguồn đạt **`83.71%`** vs **`39.16%`** (`Balanced Acc`) đoán 8 lớp. | Áp dụng **`RandomResizedCrop`, xoay, lật và `ColorJitter` nhẹ** trên `train` để làm mờ dấu vết thiết bị chụp; bắt buộc **fine-tune** CNN thay vì chỉ dùng embedding cố định. |

### 2.1. Kết quả Benchmark Baseline trên tập `Val` (`n = 2,448` — Mốc 3, `notebooks/02_baselines_and_features.ipynb`)

| Mô hình (đều giữ kín `Test`) | `Accuracy` | **`Balanced Acc`** | **`Macro-F1`** | `Macro AUC` | **`Mal AUC`** | `Spec @ 90% Sens` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_Majority_NV` (lớp đa số) | `0.5245` | `0.1250` | `0.0860` | `0.5000` | `0.5000` | `0.0000` |
| `B2a_Meta_LogReg_Bal` (chỉ bệnh án) | `0.3223` | `0.3099` | `0.1895` | `0.7522` | `0.8041` | `0.4302` |
| `B2b_Meta_HistGB_Bal` (chỉ bệnh án) | `0.3284` | `0.2900` | `0.2028` | `0.7283` | `0.7790` | `0.4445` |
| `B3a_ImgEmb_LogReg_UnW (C=0.005)` | `0.6732` | `0.3563` | `0.3874` | `0.8769` | `0.8588` | `0.6035` |
| `B3b_ImgEmb_LogReg_Bal (C=0.005)` | `0.5539` | `0.5234` | `0.3992` | `0.8603` | `0.8390` | `0.5131` |
| **`B4_Fusion_Img+Meta (C=0.005)`** | `0.5899` | **`0.5295`** | **`0.4166`** | **`0.8764`** | **`0.8696`** | **`0.6241`** |

* **Phát hiện nổi bật Mốc 3:**
  * **Đối chứng công bằng cùng `C = 0.005`:** `class_weight="balanced"` nâng đồng thời **`Balanced Accuracy` thêm `+16.71%`** (`35.63% -> 52.34%`) và **`Macro-F1` thêm `+1.18%`** (`38.74% -> 39.92%`).
  * **Multimodal Fusion (`B4`):** đẩy `Mal AUC = 0.8696` (`+3.06%`) và **`Spec @ 90% Sens = 62.41%`** (`+11.10%` so với chỉ dùng ảnh); tại ngưỡng chính xác `t* = 0.29882`, chuyển khám `1,363 / 2,448` ảnh (`55.68%`, bỏ sót `84` ca, trong đó riêng `MEL` chiếm `47/84 = 56.0%` với `Sens_MEL = 87.82%`). Nếu siết xuống `t = 0.26333`, bảo vệ được **`Sens_MEL = 90.16%`** (`Spec = 57.98%`).
  * **Thí nghiệm minh họa Data Leakage (5-fold trên `Train`):** Chia ngẫu nhiên theo ảnh gây trùng **`1,835.4` `lesion_id`/fold** và thổi phồng giả tạo **`Balanced Accuracy` thêm `+5.83%`** (`54.21%` vs `48.38%` khi chia theo `lesion_id`).
  * **Chênh lệch theo nguồn ảnh tại `t* = 0.29882` (`B4`):** `BCN` (`Sens = 93.33%`, `Spec = 42.83%`, chuyển khám `75.11%`) vs `HAM` (`Sens = 83.89%`, `Spec = 76.37%`, chuyển khám `36.16%`).

### 2.2. Kết quả Fine-tuning 7 cấu hình CNN + Ensemble trên tập `Val` (Mốc 3 GPU — `notebooks/03_cnn_finetuning.ipynb`, Colab Pro)

| Run | Kiến trúc | Xử lý lệch lớp | Meta | `TTA4 BalAcc` | `TTA4 Macro-F1` | **`TTA4 Mal AUC`** | `Sens MEL` | **`Spec @ 90%`** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1_Ensemble (0.3Eff+0.7Res)`** | `EffNet-B0 + ResNet-50` | Ensemble | Không | **`0.5811`** | **`0.5898`** | `0.9019` | `0.8342` | `0.7257` |
| **`B1_resnet50_wloss`** | `ResNet-50` | Weighted CE | Không | `0.5766` | `0.5684` | `0.8954` | `0.8238` | `0.6970` |
| **`D1_multimodal_fusion`** | `ResNet-50 + Meta MLP` | Weighted CE | **Có** | `0.5596` *(single: `0.5727`)* | `0.5733` *(single: `0.5820`)* | **`0.9123`** | **`0.8497`** | **`0.7488`** |
| `A1_effnet_wloss` | `EfficientNet-B0` | Weighted CE | Không | `0.5571` | `0.5793` | `0.8941` | `0.8497` | `0.6739` |
| `A2_effnet_sampler` | `EfficientNet-B0` | Sampler ($\alpha=0.65$) | Không | `0.5487` | `0.5330` | `0.8827` | `0.8394` | `0.6546` |
| `C1_tune_lr5e5` | `ResNet-50` (`LR=5e-5`) | Weighted CE | Không | `0.5465` | `0.5535` | `0.8960` | `0.8290` | `0.6914` |
| `B2_resnet50_sampler` | `ResNet-50` | Sampler ($\alpha=0.65$) | Không | `0.5464` | `0.5167` | `0.8849` | `0.8264` | `0.6353` |
| `C2_tune_aug_strong` | `ResNet-50` (Aug mạnh) | Weighted CE | Không | `0.5455` | `0.5533` | `0.8939` | `0.8264` | `0.6789` |

* **Kết luận kỹ thuật Mốc 3 GPU:** (1) `Weighted CE` thắng `WeightedRandomSampler` trên **cả 2 kiến trúc**; (2) **Multimodal CNN (`D1`)** đạt `Mal AUC = 0.9123` và **`Spec @ 90% = 74.88%`** (`+5.18` điểm `%` so với `ResNet-50` chỉ ảnh và `+12.47` điểm `%` so với Baseline `B4`); (3) **Ensemble (`E1`)** đạt đỉnh `BalAcc = 58.11%` và `Macro-F1 = 58.98%` — mở đường kết hợp `A1 + B1 + D1` và hiệu chuẩn **Temperature Scaling** ở Mốc 4.

### 2.3. Kết quả Đánh giá Chính thức trên tập `Test` (`n = 2,575`, chấm đúng 1 lần — Mốc 4, `notebooks/04_calibration_test_and_xai.ipynb`)

Khóa mô hình **`E2 = 0.15 A1 + 0.35 B1 + 0.50 D1`** (`Val BalAcc = 59.36%`, `Macro-F1 = 61.22%`), hiệu chuẩn **Temperature Scaling ($T^* = 1.0927$, `ECE = 0.031`, `NLL: 0.7076 -> 0.7052`)**, khóa 4 chính sách ngưỡng `P1..P4` trên `Val` rồi đánh giá **đúng 1 lần duy nhất** trên `Test (2,575)` kèm **Bootstrap `2,000` lần theo cụm `lesion_id`**:

| Thước đo trên `Test` (`E2 Calibrated`, `P1`: `t* = 0.29822`) | Ước lượng điểm | Khoảng tin cậy `95% CI` |
| :--- | :---: | :---: |
| **Accuracy (8 lớp)** | `72.00%` | `[69.05%, 74.73%]` |
| **Balanced Accuracy (8 lớp)** | `50.04%` | `[44.14%, 57.29%]` |
| **Macro-F1 (8 lớp)** | `51.03%` | `[44.91%, 56.83%]` |
| **Macro ROC-AUC (8 lớp OvR)** | **`0.9244`** | *(`VASC=0.9581`, `DF=0.9531`, `BCC=0.9498`)* |
| **Malignant ROC-AUC** | **`0.9012`** | **`[0.8793, 0.9210]`** |
| **Sensitivity chuyển khám gộp (`P1`)** | `88.95%` | `[85.83%, 91.87%]` |
| **Sensitivity riêng `MEL` (`P1`)** | `81.63%` | `[75.18%, 87.05%]` |
| **Specificity (`P1`)** | `70.79%` | `[67.31%, 74.33%]` |
| **Tỷ lệ chuyển khám (`P1`)** | `51.46%` (`1,325 / 2,575`) | `[48.05%, 54.59%]` |

* **Phát hiện XAI, phân rã 71% & Hậu kiểm Logit Adjustment:**
  * **ROC-AUC 8 lớp & phân rã mức giảm:** `Macro ROC-AUC = 0.9244`, nhưng riêng 2 lớp hiếm **`VASC` (`12` cụm tổn thương test, AUC `0.9581`)** và **`DF` (`13` cụm, AUC `0.9531`)** chiếm **`71.0%`** mức giảm `Balanced Accuracy` từ `Val` (`59.36%`) xuống `Test` (`50.04%`).
  * **Hậu kiểm Logit Adjustment (`t04f_logit_adjustment_ablation.csv`, chọn $\tau$ duy nhất trên `Val`, giữ nguyên `v1` chính thức):** $\tau = 0.76$ nâng `Val BalAcc` lên **`65.05%`** và `Test BalAcc` lên **`53.32%`** (`+3.28` điểm `%`); $\tau = 0.30$ đạt `Test BalAcc = 52.65%` trong khi giữ nguyên `Macro-F1 = 50.80%` và không đổi `Mal AUC = 0.9012`.
  * **Grad-CAM (nhánh `D1` chiếm 50% trọng số `E2`) & `AttentionLift`:** `30` ca đúng đạt `AttentionInsideMask = 0.4237` (`AttentionLift = 2.519x`) vs `30` ca sai `0.4069` (`1.609x`); trong nhóm sai, **`BCN` (`0.3518`) thấp hơn hẳn `HAM` (`0.4458`)** và `BCN_Artifact_err` (góc đen TB `30.1%`) tụt xuống **`0.147` (`14.7%`)**.
  * **Phản thực Metadata, Thiếu Metadata & Kiểm định OOD cố định (`t04g`, `t04h`):** Đổi vị trí sang `palms/soles` (giữ nguyên ảnh) làm `P(MEL)` tăng `+5.84%` (`FlipCls = 11.50%`), trực tiếp `Age_25` vs `Age_75` làm đổi chuyển khám `17.63%`, phản thực giới tính ít nhạy (`FlipRef <= 0.82%`; thực tế nữ `Sens 90.09%` vs nam `87.95%`); che toàn bộ metadata (`All_Unknown`) vẫn giữ `Mal AUC = 0.8929` nhưng bỏ sót thêm `44` ca (`FN: 106 -> 150`, `Sens 84.36%`). Bộ OOD cố định `100` ảnh đạt **`AUROC = 1.0000`** (`100%` TPR, `Val FPR = 1.02%`, `Indep Test FPR = 2.50%` tại `p1% = 0.7845`).
  * **Thí nghiệm điểm thưởng trên `280` ảnh gốc ISIC 2019 chưa tiền xử lý (`t04i`, `src/eval_raw_isic_images.py`, `275` cụm `lesion_id`):** `BalAcc` giảm từ `52.86% -> 30.97%`, `Sens P1` từ `88.14% -> 53.39%` (Paired Cluster Bootstrap 5,000 lần: `95% CI` hoàn toàn âm; bỏ sót thêm `41` ca ác tính `FN: 14 -> 55`), `ECE` tăng `0.0821 -> 0.2941` dù `Mal AUC` giữ `0.8842`. Bộ OOD phân loại 3 mức loại trừ lẫn nhau trên ảnh gốc: **Từ chối `57.86%` (`162`)**, **Chỉ cảnh báo `27.50%` (`77`)**, **Chấp nhận `14.64%` (`41`)**.
  * Xem đầy đủ bảng 4 chính sách `P1..P4`, ROC-AUC 8 lớp, Domain Shift theo nguồn và giới hạn lâm sàng tại [reports/MODEL_CARD.md](reports/MODEL_CARD.md).

---

## 3. Dataset & Cơ cấu 8 lớp tổn thương da

* **Nguồn dữ liệu:** [ISIC 2019 Preprocessed, Leakage-Free Split (Kaggle)](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split) (`~0.35 GB`).
* **Quy mô:** `25,331` ảnh RGB `224×224`, `masks/` phân đoạn tự động (`mask_ratio` trung bình `27.41%`) và `labels.csv`.
* **Phân chia cố định theo `lesion_id`:** `Train = 20,308` (`80.17%`) | `Val = 2,448` (`9.66%`) | `Test = 2,575` (`10.17%`).

| Mã lớp | Tên bệnh học | Nhóm lâm sàng | Tổng ảnh | Tỷ lệ (%) | Train / Val / Test |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **NV** | Melanocytic Nevus (Nốt ruồi sắc tố) | Lành tính (`0`) | 12,875 | 50.83% | 10,284 / 1,284 / 1,307 |
| **MEL** | Melanoma (Ung thư hắc tố) | **Ác tính — Chuyển khám (`1`)** | 4,522 | 17.85% | 3,695 / 386 / 441 |
| **BCC** | Basal Cell Carcinoma (Ung thư TB đáy) | **Ác tính — Chuyển khám (`1`)** | 3,323 | 13.12% | 2,591 / 339 / 393 |
| **BKL** | Benign Keratosis (Dày sừng lành tính) | Lành tính (`0`) | 2,624 | 10.36% | 2,115 / 248 / 261 |
| **AK** | Actinic Keratosis (Dày sừng quang hóa) | **Tiền ung thư — Chuyển khám (`1`)** | 867 | 3.42% | 725 / 57 / 85 |
| **SCC** | Squamous Cell Carcinoma (Ung thư TB vảy) | **Ác tính — Chuyển khám (`1`)** | 628 | 2.48% | 526 / 62 / 40 |
| **VASC** | Vascular Lesion (Tổn thương mạch máu) | Lành tính (`0`) | 253 | 1.00% | 186 / 41 / 26 |
| **DF** | Dermatofibroma (U xơ da lành tính) | Lành tính (`0`) | 239 | 0.94% | 186 / 31 / 22 |

---

## 4. Cấu trúc kho mã nguồn

```text
ml13-skin-lesion-classification/
├── README.md                                  # Tài liệu tổng quan, kết quả EDA & hướng dẫn chạy
├── requirements.txt                           # Danh sách thư viện Python
├── .gitignore                                 # Bỏ qua ảnh dữ liệu thô, trọng số lớn và cache
├── data/
│   ├── download_data.py                       # Script tải dataset từ Kaggle
│   └── verify_dataset.py                      # Kiểm tra toàn vẹn file và 0% rò rỉ lesion_id
├── notebooks/
│   ├── 01_eda_and_plan.ipynb                  # [Mốc 2] EDA chuyên sâu, kế hoạch tiền xử lý & chỉ số
│   ├── 02_baselines_and_features.ipynb        # [Mốc 3] 6 Baseline, Fusion Img+Meta, Mask-Crop & Leakage 5-fold
│   ├── 03_cnn_finetuning.ipynb                # [Mốc 3] Fine-tune 7 cấu hình CNN + Multimodal + TTA-4 (Colab Pro)
│   └── 04_calibration_test_and_xai.ipynb      # [Mốc 4] Temperature Scaling, Test 1 lần + Bootstrap 2000x & Grad-CAM
├── src/
│   ├── __init__.py
│   ├── ml13_utils.py                          # PortableMetadataEncoder (JSON/NumPy), mask-crop, Logit Adj & ngưỡng
│   ├── cnn_models.py                          # MultimodalSkinNet, Temperature Scaling, Bootstrap CI & Grad-CAM
│   ├── extract_embeddings.py                  # Script tái lập cache embedding MobileNetV3-Small
│   ├── run_test_inference.py                  # Script tái lập test_logits_A1_B1_D1_tta4.npz từ 3 checkpoint khóa
│   └── eval_raw_isic_images.py                # [Điểm thưởng] Tải & đánh giá 280 ảnh gốc ISIC 2019 chưa tiền xử lý
├── tests/
│   └── test_ml13_pipeline.py                  # 9 Unit tests kiểm chứng toàn bộ pipeline & portable encoder
├── models/
│   ├── meta_preprocessor_params.json          # Bộ mã hóa siêu dữ liệu thuần JSON/NumPy (không lỗi lệch sklearn)
│   ├── ood_mobilenetv3_reference.npz          # 64 prototype MobileNetV3-Small phát hiện ảnh ngoài miền (OOD)
│   └── locked_deployment_config.json          # Cấu hình khóa E2 (trọng số, T* = 1.0927, 4 ngưỡng P1..P4)
├── app/
│   └── app.py                                 # [Mốc 4] Ứng dụng Demo Streamlit 4 trang (Triage + OOD + Grad-CAM + Model Card)
└── reports/
    ├── De_xuat_Du_an_Tuan1_ML13.docx          # [Mốc 1] Đề xuất dự án ML13 (2–3 trang)
    ├── MODEL_CARD.md                          # [Mốc 4] Model Card lâm sàng & giới hạn sử dụng
    └── tables/                                # Bảng kết quả t02..t04d (CSV đối chiếu báo cáo)
```

---

## 5. Hướng dẫn cài đặt & tái lập toàn bộ dự án

```bash
# 1. Clone kho mã nguồn
git clone https://github.com/pquang0407/ml13-skin-lesion-classification.git
cd ml13-skin-lesion-classification

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Tải & đồng bộ dataset từ Kaggle vào ../archive
python data/download_data.py --out_dir ../archive

# 4. Kiểm chứng tự động số lượng ảnh (25,331) và 0% rò rỉ lesion_id
python data/verify_dataset.py --data_dir "../archive"

# 5. Chạy bộ 9 Unit Tests (kiểm tra tiền xử lý, portable JSON encoder, ngưỡng chính xác, Logit Adj, 0 overlap)
python tests/test_ml13_pipeline.py

# 6. Chạy tuần tự Notebook Mốc 2 (EDA) & Mốc 3 (Baselines + Leakage 5-fold, tự tạo cache embedding nếu chưa có)
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda_and_plan.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_baselines_and_features.ipynb

# 7. Chạy Notebook 03 (7 cấu hình CNN + Multimodal Fusion + TTA-4 + Ensemble) trên Google Colab Pro (GPU A100/L4)
#    -> Mở notebooks/03_cnn_finetuning.ipynb trên Colab, chọn GPU A100 (~12-18 phút) hoặc L4 (~25 phút) và bấm Run All.
#    -> Hoặc tải sẵn 3 checkpoint khóa (best_A1/B1/D1*.pt) và các tệp val_logits_*.npz
#       từ Google Drive dự án: https://drive.google.com/drive/folders/1QRLbncZHxJTV4wFal_bZSiaHNtYhEYZR
#       đặt vào thư mục models/, rồi chạy tái lập logits Test và thí nghiệm ảnh gốc (trước khi chạy Notebook 04):
python src/run_test_inference.py --archive_dir ../archive --models_dir models
python src/eval_raw_isic_images.py --archive_dir ../archive --models_dir models --n_samples 300

# 8. Chạy Notebook Mốc 4 (Calibration, Test 1 lần + Bootstrap 2,000x, ROC-AUC 8 lớp, Logit Adj, Phản thực, OOD & Ảnh gốc)
python -m nbconvert --to notebook --execute --inplace notebooks/04_calibration_test_and_xai.ipynb

# 9. Khởi chạy ứng dụng Demo Streamlit 4 trang (OOD + TTA-4 khóa + Grad-CAM)
streamlit run app/app.py
```

* **Thời gian chạy ước tính:** `01_eda_and_plan.ipynb` (~1 phút CPU); trích embedding lần đầu `src/extract_embeddings.py` (~10 phút CPU, lưu đệm dùng lại tức thì); `02_baselines_and_features.ipynb` (~2.5 phút CPU); `03_cnn_finetuning.ipynb` (~12–18 phút trên Colab Pro A100).

---

## 6. Lộ trình thực hiện (5 mốc)

| Mốc | Thời hạn | Nội dung trọng tâm | Sản phẩm | Trạng thái |
| :---: | :---: | :--- | :--- | :---: |
| **Mốc 1** | Tuần 1 | Đề xuất dự án, khởi tạo Git, tải & kiểm chứng dataset không rò rỉ, từ điển dữ liệu. | `reports/De_xuat_Du_an_Tuan1_ML13.docx` + Git | **Hoàn thành** |
| **Mốc 2** | Tuần 2 | EDA chuyên sâu (lệch lớp, nguồn ảnh, `dHash`, `MNAR`, góc đen vignetting, t-SNE), chốt kế hoạch tiền xử lý & chỉ số. | `notebooks/01_eda_and_plan.ipynb` | **Hoàn thành** |
| **Mốc 3** | Tuần 3 | 6 Baseline CPU + thí nghiệm Data Leakage 5-fold + **7 cấu hình CNN Fine-tuning (`EfficientNet-B0`, `ResNet-50`, Tuning `LR/Aug`, `Multimodal CNN`, `TTA-4`, `Ensemble`)** chạy xong trên Colab Pro. | `02_baselines_and_features.ipynb`, `03_cnn_finetuning.ipynb`, `t02..t03` | **Hoàn thành 100%** |
| **Mốc 4** | Tuần 4 | Khóa Ensemble `E2`, Temperature Scaling (`T*=1.0927`), 4 chính sách ngưỡng `P1..P4`, chấm `Test` 1 lần + Bootstrap 2,000× theo `lesion_id`, Grad-CAM `AttentionInsideMask` (30 ca sai), **Model Card** & **Demo Streamlit 4 trang**. | `04_calibration_test_and_xai.ipynb`, `app/app.py`, `reports/MODEL_CARD.md`, `t04..t04d` | **Hoàn thành 100%** |
| **Mốc 5** | Tuần thi | Hoàn thiện báo cáo tổng kết PDF, slide bảo vệ, video demo dự phòng và bảo vệ vấn đáp. | Báo cáo + Slide + Video | Tiếp theo |

---

## 7. Trích dẫn nguồn dữ liệu & Tuyên bố giới hạn y khoa

* **Giấy phép & Nguồn dữ liệu:** Bộ dữ liệu tuân theo giấy phép **CC BY-NC 4.0** (chỉ dùng cho mục đích học thuật, phi thương mại). Dữ liệu gốc từ **ISIC 2019 Challenge**, tổng hợp từ **HAM10000** (ĐH Y Vienna), **BCN_20000** (Bệnh viện Clínic Barcelona) và **MSK** (Memorial Sloan Kettering Cancer Center).
* **Giới hạn y khoa:** Hệ thống chỉ áp dụng cho ảnh soi da (*dermoscopy*), không áp dụng cho ảnh chụp bằng điện thoại thông thường. Dữ liệu chủ yếu từ bệnh nhân da sáng (châu Âu, Úc, Hoa Kỳ) nên chưa được kiểm định trên làn da châu Á. Kết quả chỉ mang tính chất hỗ trợ sàng lọc, **không thay thế chẩn đoán mô bệnh học của bác sĩ chuyên khoa**.
