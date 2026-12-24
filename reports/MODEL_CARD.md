# Model Card — ML13 Skin Lesion Classification & Triage (`D5` · DenseNet-121)

## 1. Thông tin tổng quan
- **Đề tài:** ML13 — Phân loại 8 lớp tổn thương da từ ảnh soi da (Dermoscopy) & Chọn ngưỡng chuyển khám chuyên khoa.
- **Nhóm thực hiện:** Nguyễn Văn Phú Quang (`2451267575`) & Lê Quang Huy (`2451267572`), lớp `S27-66TTNT`, Trường Đại học Thủy Lợi — Phân hiệu.
- **Mô hình chính thức:** **`D5` — DenseNet-121 Multi-Scale Multi-Task 3-Seed Ensemble** (`seed 75, 42, 123`; tổng `22.186.299` tham số = `22,19M`; `7.395.433` tham số/mô hình).
- **Hệ thống 5 cấu hình đối chứng thuần DenseNet-121:**
  - `D1`: `DenseNet-121 + Metadata MLP + Multi-Task` (`7.230.441` tham số) — Mô hình cơ sở.
  - `D2`: `D1 + Mask-Aware Crop` (`7.230.441` tham số) — Đánh giá hiệu quả mask.
  - `D3`: `D2 + Multi-Scale Fusion (DB2 + DB3 + DB4 -> 384)` (`7.395.433` tham số) — Đánh giá đặc trưng đa tầng.
  - `D4`: `D3 + Label Smoothing 0,05` (`7.395.433` tham số) — Mô hình đơn hoàn chỉnh.
  - **`D5`**: Ensemble 3 seed `D4` (`75, 42, 123`) + Logit Adjustment ($\tau = 0,20$) — **Mô hình chính thức**.

## 2. Dữ liệu & Chống rò rỉ
- **Bộ dữ liệu:** ISIC 2019 (25.331 ảnh `224x224`, 8 lớp: `AK, BCC, BKL, DF, MEL, NV, SCC, VASC`).
- **Phân chia cố định theo `lesion_id`:** `Train = 20.308` | `Val = 2.448` | `Test = 2.575` (giao nhau `lesion_id` giữa 3 tập `= 0`).
- **Lưu ý minh bạch học thuật:** Tập Test (`2.575` ảnh) từng được quan sát trong các vòng đối chứng trước; do đó kết quả `D5` dưới đây là đánh giá cấu hình đã khóa cuối cùng trên tập Test hiện có.

## 3. Hiệu năng chính thức trên Validation & Test (`n = 2.575`)
| Chế độ suy luận | Forward/ảnh | Latency (L4) | Val BalAcc | Test Acc | Test BalAcc (95% CI) | Test Macro-F1 | Test MalAUC | Test Sens P1 | Test Sens MEL | Test Spec P1 | Test ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D5 Accurate (TTA-4 — Báo cáo khóa)** | 12 | 253,34 ms | **68,49%** | **69,75%** | 56,08% (`50,15–63,54%`) | **49,40%** | **0,9029** | 89,16% | 83,22% | **73,14%** | 4,56% |
| **D5 Fast (Single — Ưu tiên Demo)** | **3** | **62,81 ms** | 66,67% | 69,32% | **56,45%** (`50,77–63,68%`) | 49,17% | 0,9007 | **90,30%** | **85,71%** | 72,09% | **4,02%** |

- **Hiệu chuẩn xác suất (Temperature Scaling trên Validation):**
  - `D5 Accurate`: $T^* = 0,7155$, `Val ECE` giảm từ `10,96%` xuống **`1,33%`**.
  - `D5 Fast`: $T^* = 0,7355$, `Val ECE` giảm từ `10,09%` xuống **`1,77%`**.
- **Chính sách chuyển khám `P1–P4` (D5 Accurate trên Test):** `P1` (`Sens 89,16%`, `Spec 73,14%`, bỏ sót `104` ca / `74` MEL); `P3` (`Sens 94,16%`, `Sens MEL 90,93%`, `Spec 65,47%`, giảm `48` ca bỏ sót tổng và `34` ca bỏ sót MEL).

## 4. Domain Shift, An toàn đầu vào & Giới hạn lâm sàng
- **Domain Shift giữa nguồn ảnh:** Trên Test, `HAM10000` đạt `60,15%` BalAcc trong khi `BCN` (chiếm `50,1%` Test) đạt `48,32%` BalAcc; ngưỡng `P1` hoạt động lệch giữa hai nguồn (`HAM: Sens 79,89% / Spec 84,19%` vs `BCN: Sens 92,86% / Spec 54,63%`).
- **Phát hiện ngoài miền (OOD):** Tích hợp `MobileNetV3-Small` + 64 prototypes tập Train để từ chối ảnh không phải ảnh soi da chuẩn.
- **Giới hạn sử dụng:** Chỉ phục vụ mục đích nghiên cứu học thuật trên ảnh soi da (dermoscopy); **tuyệt đối không sử dụng để chẩn đoán hay thay thế bác sĩ chuyên khoa da liễu**.
