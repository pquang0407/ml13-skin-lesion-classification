# Nhật ký Tiến độ Đồ án ML13 — Skin Lesion Classification (`DenseNet-121` · `D1 → D5`)

- **Thành viên:** Nguyễn Văn Phú Quang (`2451267575`) & Lê Quang Huy (`2451267572`) — Lớp `S27-66TTNT`.
- **Kho mã nguồn:** https://github.com/pquang0407/ml13-skin-lesion-classification
- **Google Slides (9 slide đồng bộ `D1–D5`):** https://docs.google.com/presentation/d/19o9cuhzy_Wu52kINvuAKCbEdnXNT08EnJEPNv4fPM2A/edit

## Các mốc đã hoàn thành
1. **Tuần 1 — Thiết lập hệ thống & Dữ liệu (`data/`, `src/ml13_utils.py`):**
   - Tải và xác minh `25.331` ảnh ISIC 2019 (`Train 20.308 / Val 2.448 / Test 2.575`), giao nhau `lesion_id = 0`.
2. **Tuần 2 — EDA & Kế hoạch tiền xử lý (`notebooks/01_eda_and_plan.ipynb`):**
   - Phân tích mất cân bằng lớp (`53,9x`), dHash 64-bit, dữ liệu thiếu theo nguồn, 41% ảnh `BCN` có 4 góc đen, t-SNE & 5-NN phát hiện Shortcut Learning theo nguồn ảnh.
3. **Tuần 3 — Baseline, Leakage 5-Fold & 5 cấu hình thuần `DenseNet-121` (`notebooks/02_baselines_and_features.ipynb`, `notebooks/03_cnn_finetuning.ipynb`):**
   - 6 Baseline (`B1–B4`, mạnh nhất `B4: BalAcc 52,95%, Macro-F1 41,66%, Spec@90 62,41%`) và thí nghiệm Leakage 5-Fold (`+5,83` điểm % khi chia ngẫu nhiên).
   - Chốt hệ thống thuần nhất **5 mô hình `DenseNet-121`**: `D1` (`7,23M`, Val `62,15%`), `D2` (`7,23M`, `61,88%`), `D3` (`7,40M`, `61,62%`), `D4` (`7,40M`, `63,71% / 66,57% LA`), **`D5`** (`22,19M`, Ensemble 3 seed `75, 42, 123`, `tau = 0,20`: **Val `68,49%` BalAcc, `61,48%` Macro-F1, `79,80%` Spec@90**).
   - Xóa bỏ toàn bộ nhánh dư thừa (`E1`, `E2`, ResNet-50, EfficientNet-B0, ConvNeXt, `03b`, `03c`, `04b`).
4. **Tuần 4 — Hiệu chuẩn, Đánh giá Test, XAI & Ứng dụng Demo (`notebooks/04_calibration_test_and_xai.ipynb`, `app/app.py`):**
   - Temperature Scaling: `Val ECE 10,96% -> 1,33%` (`D5 Accurate`), `10,09% -> 1,77%` (`D5 Fast`).
   - Test (`n = 2.575`, Bootstrap 2.000x): **`D5 Accurate`** (`Acc 69,75%`, `BalAcc 56,08%`, `Macro-F1 49,40%`, `Sens P1 89,16%`, `Spec P1 73,14%`, `253,34 ms`) và **`D5 Fast`** (`Acc 69,32%`, `BalAcc 56,45%`, `Sens P1 90,30%`, `Sens MEL 85,71%`, `62,81 ms`).
   - Đồng bộ toàn bộ: `app/app.py` (2 chế độ `Fast` mặc định + `Accurate`, Grad-CAM, OOD), `reports/Bao_cao_ML13_Tuan1_den_Tuan3.docx`, `reports/Slide_ML13_Tuan3.pptx`, `reports/MODEL_CARD.md`, `README.md`, và `12/12` unit test PASS.
