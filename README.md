# ML13 — Phân loại tổn thương da từ ảnh soi da và chọn ngưỡng chuyển khám chuyên khoa

**Skin Lesion Classification from Dermoscopy Images with Referral Thresholds**

## 1. Giới thiệu bài toán
- **Lĩnh vực:** Y tế, Thị giác máy tính (Computer Vision).
- **Bài toán chính:** Phân loại 8 loại tổn thương da từ ảnh soi da (`224x224`) kết hợp siêu dữ liệu lâm sàng (`age_approx`, `sex`, `anatom_site_general`), xử lý mất cân bằng lớp mạnh và chia dữ liệu **không rò rỉ theo tổn thương (`lesion_id`)**.
- **Bài toán phụ (lâm sàng):** Gộp xác suất nhóm ác tính / tiền ung thư (`MEL + BCC + SCC + AK`) và chọn **ngưỡng chuyển khám chuyên khoa trên tập Validation** đạt độ nhạy (Sensitivity/Recall) `>= 0.90`, kèm báo cáo độ đặc hiệu và tỷ lệ ca cần chuyển khám trên tập Test.
- **Mốc kỳ vọng:** `Balanced Accuracy >= 0.65` trên tập Test với mô hình tinh chỉnh; độ nhạy nhóm ác tính `>= 0.90`.

## 2. Dataset & Giấy phép
- **Nguồn:** [ISIC 2019 Preprocessed, Leakage-Free Split (Kaggle)](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split) (`~0.35 GB`).
- **Quy mô:** `25,331` ảnh RGB (`224x224`), `masks/` tự động và `labels.csv`, chia sẵn không rò rỉ: `Train: 20,308` | `Val: 2,448` | `Test: 2,575`.
- **8 lớp tổn thương:** `NV` (51%), `MEL`, `BCC`, `BKL`, `AK`, `SCC`, `VASC`, `DF`.
- **Giấy phép & Trích dẫn:** CC BY-NC 4.0 (phi thương mại). Dữ liệu gốc từ **ISIC 2019 Challenge** gồm **HAM10000** (ĐH Y Vienna), **BCN_20000** (BV Clínic Barcelona) và **MSK**.

## 3. Cấu trúc kho mã nguồn
```text
ml13-skin-lesion-classification/
├── README.md                 # Hướng dẫn cài đặt, chạy và thông tin dự án
├── requirements.txt          # Danh sách thư viện Python
├── .gitignore                # Chặn ảnh, dữ liệu thô và file trọng số lớn
├── data/
│   ├── download_data.py      # Script tải dữ liệu từ Kaggle
│   └── verify_dataset.py     # Script kiểm tra số lượng ảnh và 0% rò rỉ lesion_id
├── notebooks/                # 01_eda, 02_features, 03_models, 04_error_analysis
├── src/                      # Mã nguồn tiền xử lý, mô hình, đánh giá, Grad-CAM
├── models/                   # Chứa link tải trọng số mô hình đã huấn luyện
├── app/                      # Ứng dụng demo Streamlit/Gradio
└── reports/                  # Đề xuất Tuần 1, Báo cáo, Model Card, Slide
```

## 4. Hướng dẫn cài đặt & kiểm chứng dữ liệu
```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Tải dataset (cần tài khoản Kaggle) hoặc giải nén thủ công vào data/raw/isic2019
python data/download_data.py

# 3. Kiểm tra tính toàn vẹn dữ liệu và xác nhận không rò rỉ lesion_id
python data/verify_dataset.py --data_dir "D:/bigData/final_exam/archive"
```

## 5. Tiến độ thực hiện (4 mốc chính + Tuần thi)
- **Mốc 1 (Tuần 1):** Đề xuất dự án (2–3 trang), kho Git, script tải & kiểm chứng không rò rỉ dữ liệu.
- **Mốc 2 (Tuần 2):** Notebook EDA chuyên sâu (ảnh, siêu dữ liệu, đường tắt nguồn ảnh, t-SNE/UMAP), kế hoạch tiền xử lý & chỉ số đánh giá.
- **Mốc 3 (Tuần 3):** Baseline (Majority, Metadata + GBDT, Frozen Embedding + LR) và ít nhất 2 kiến trúc CNN tinh chỉnh (`EfficientNet-B0`, `ConvNeXt-Tiny`/`ResNet-50`) trên Kaggle/Colab GPU T4.
- **Mốc 4 (Tuần 4):** Hiệu chỉnh xác suất (Temperature Scaling), chọn ngưỡng chuyển khám trên Validation, đánh giá Test 1 lần duy nhất + Bootstrap 95% CI, thí nghiệm chứng minh rò rỉ, phân tích 30 ca sai + Grad-CAM, hoàn thiện App Demo & Model Card.

## 6. Tuyên bố giới hạn y khoa
Ứng dụng chỉ phục vụ mục đích học thuật và hỗ trợ sàng lọc ảnh soi da (*dermoscopy*), không áp dụng cho ảnh chụp điện thoại thông thường và không thay thế chẩn đoán mô bệnh học của bác sĩ chuyên khoa.
