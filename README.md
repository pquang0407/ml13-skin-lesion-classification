# ML13 — Skin Lesion Classification & Specialist Triage (`DenseNet-121` · `D1 → D5`)

**Nhóm thực hiện:** Nguyễn Văn Phú Quang (`2451267575`) & Lê Quang Huy (`2451267572`) — Lớp `S27-66TTNT`, Trường Đại học Thủy Lợi (Phân hiệu).

## 1. Tổng quan kiến trúc & 5 cấu hình thuần `DenseNet-121`

Dự án giải quyết đồng thời hai bài toán trên bộ ảnh soi da **ISIC 2019** (`25.331` ảnh, 8 lớp, chia cố định không trùng `lesion_id`: `Train 20.308 / Val 2.448 / Test 2.575`):
1. **Phân loại 8 lớp tổn thương da:** `AK, BCC, BKL, DF, MEL, NV, SCC, VASC`.
2. **Sàng lọc chuyển khám chuyên khoa:** Nhóm nguy cơ `{AK, BCC, MEL, SCC}` với mục tiêu độ nhạy `Sensitivity >= 90%` chọn ngưỡng khóa trên Validation.

Toàn bộ phần Học sâu tập trung thuần nhất trên một họ kiến trúc **`DenseNet-121`** qua **5 cấu hình tiến hóa `D1 → D5`**:

| Model | Thành phần cải tiến | Tổng tham số | Val BalAcc | Val Macro-F1 | Val Spec@90 | Vai trò |
|---|---|---:|---:|---:|---:|---|
| **D1** | `DenseNet-121` + Metadata MLP + Multi-Task (`WCE + 0,3·BCE`) | `7.230.441` | 62,15% | 58,72% | 75,00% | Mô hình cơ sở |
| **D2** | `D1` + `Mask-Aware Crop` (giữ `>= 90%` mask khi Train) | `7.230.441` | 61,88% | 57,64% | 75,62% | Đánh giá hiệu quả mask |
| **D3** | `D2` + `Multi-Scale Feature Fusion` (`DB2+DB3+DB4 -> 384`) | `7.395.433` | 61,62% | 60,10% | 74,31% | Đánh giá đặc trưng đa tầng |
| **D4** | `D3` + `Label Smoothing 0,05` | `7.395.433` | 63,71% *(66,57% LA)* | 60,34% | 75,87% | Mô hình đơn hoàn chỉnh |
| **D5** | **Ensemble 3 seed `D4` (`75, 42, 123`) + Logit Adjustment ($\tau = 0,20$)** | **`22.186.299`** | **68,49%** *(Acc)* / 66,67% *(Fast)* | **61,48%** | **79,80%** | **Mô hình chính thức** |

## 2. Kết quả chính thức trên Tập Test (`n = 2.575`) — Mô hình `D5`

| Chỉ số Test | D5 Accurate (`TTA-4`, 12 fwd — Báo cáo khóa) | D5 Fast (`Single`, 3 fwd — Ưu tiên Demo) |
|---|---:|---:|
| Accuracy | **69,75%** | 69,32% |
| Balanced Accuracy | 56,08% (`95% CI: 50,15%–63,54%`) | **56,45%** (`95% CI: 50,77%–63,68%`) |
| Macro-F1 | **49,40%** | 49,17% |
| Macro ROC-AUC / MalAUC | **0,9223 / 0,9029** | 0,9195 / 0,9007 |
| Sensitivity P1 (nhóm nguy cơ) | 89,16% | **90,30%** |
| Sensitivity MEL (P1) | 83,22% | **85,71%** |
| Specificity P1 | **73,14%** | 72,09% |
| ECE sau Temperature Scaling | 4,56% (`Val: 10,96% -> 1,33%`) | **4,02%** (`Val: 10,09% -> 1,77%`) |
| Latency (Batch=1, NVIDIA L4) | 253,34 ms | **62,81 ms** |

## 3. Cấu trúc kho mã nguồn
- `notebooks/01_eda_and_plan.ipynb` — EDA, lệch lớp, dHash, góc đen `BCN`, t-SNE & 5-NN.
- `notebooks/02_baselines_and_features.ipynb` — 6 Baseline (`B1–B4`) & Thí nghiệm rò rỉ dữ liệu 5-Fold (`+5,83` điểm %).
- `notebooks/03_cnn_finetuning.ipynb` — Phân rã tham số từng lớp/khối & Tiến trình **5 mô hình `D1 → D5`** trên Validation.
- `notebooks/04_calibration_test_and_xai.ipynb` — Temperature Scaling, Test `2.575` ảnh, Bootstrap 2.000x, Domain Shift, 30 ca lỗi & OOD.
- `app/app.py` — Ứng dụng Streamlit cho **`D5`** (mặc định **Fast Mode**, tùy chọn **Accurate Mode**, Grad-CAM & OOD).
- `src/densenet_multitask.py`, `src/ml13_utils.py`, `src/run_test_inference.py` — Mã nguồn cốt lõi.
- `reports/Bao_cao_ML13_Tuan1_den_Tuan3.docx`, `reports/Slide_ML13_Tuan3.pptx`, `reports/MODEL_CARD.md` — Báo cáo, Slide & Model Card.

## 4. Hướng dẫn cài đặt, tải dữ liệu & tái lập

### 4.1. Cài đặt môi trường & Tải dữ liệu Kaggle
```bash
pip install -r requirements-ml13.txt
python data/download_data.py
python data/verify_dataset.py
```

### 4.2. Tải 3 checkpoint đã huấn luyện của `D5` (không lưu trực tiếp trên Git do dung lượng)
- **Thư mục Google Drive chứa trọng số chính thức (`~30,2 MB` / tệp, tổng `90,68 MB` / `86,48 MiB`):**
  https://drive.google.com/drive/folders/1x-ZnzauuqPRwh0HuDmcPufV-6we_4zNH
- Tải 3 tệp sau và đặt vào đúng thư mục `models/densenet_d1_d5/checkpoints/` với tên chuẩn hóa:
  - `D14_D6_densenet121_wce_ls005_s75.pt` -> `models/densenet_d1_d5/checkpoints/D4_s75.pt`
  - `D16a_D14_densenet121_wce_ls005_s42.pt` -> `models/densenet_d1_d5/checkpoints/D4_s42.pt`
  - `D16b_D14_densenet121_wce_ls005_s123.pt` -> `models/densenet_d1_d5/checkpoints/D4_s123.pt`

### 4.3. Huấn luyện lại, Kiểm thử & Chạy ứng dụng Demo
```bash
# Kiểm thử tự động (13 unit test — bao gồm forward, Grad-CAM và 1 bước train/backward)
pytest tests/

# Tái lập huấn luyện 2 giai đoạn D1 -> D5: mở notebooks/03_cnn_finetuning.ipynb và đặt RUN_TRAINING = True
# Tái lập suy luận tập Test cho D5:
python src/run_test_inference.py

# Tái lập bảng & lưới Grad-CAM 30 ca lỗi của D5:
python src/audit_d5_errors.py

# Chạy ứng dụng Demo Streamlit (mặc định D5 Fast Mode · tùy chọn D5 Accurate Mode)
streamlit run app/app.py
```
