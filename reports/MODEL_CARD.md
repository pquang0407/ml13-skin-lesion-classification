# Model Card — ML13 Skin Lesion Classification (ISIC 2019 Original)

> *Trạng thái:* Đã hoàn tất toàn bộ giai đoạn phát triển và kiểm định nội bộ A–G (Validation Fold 3 `F5b = 72,97%` BalAcc / `66,87%` F1 / `80,90%` Spec@90; Grouped 5-Fold OOF `25.327` ảnh của `E5` đơn khóa `ep=7` đạt **`66,24%` BalAcc / `92,75%` Risk AUC / `77,89%` Spec@90**); chuẩn bị chạy Notebook 08 đánh giá **Official Test (`8.238` ảnh)** & Grad-CAM. Phiên bản thử nghiệm cũ trên bộ Kaggle `224×224` (`D1–D5`) được lưu tại Git tag `legacy-kaggle-224-v5`.

## 1. Thông tin chung
- **Bài toán:** Phân loại 8 loại tổn thương da liễu (`AK, BCC, BKL, DF, MEL, NV, SCC, VASC`) và sàng lọc nhóm nguy cơ cao (`AK, BCC, MEL, SCC`) trên ảnh soi da kết hợp siêu dữ liệu lâm sàng.
- **Bộ dữ liệu chính thức:** ISIC 2019 Challenge Original (`25.331` ảnh Training $\rightarrow$ `25.327` ảnh hợp lệ sau khi loại `4` ảnh trùng `SHA-256` mâu thuẫn nhãn `MEL`/`NV`; `8.238` ảnh Official Test gồm `2.047` ảnh `UNK` được cách ly cho đánh giá cuối).
- **Giao thức chia dữ liệu:** `5-fold StratifiedGroupKFold` trên `unified_group_id` (hợp nhất `SHA-256` + `lesion_id` + near-duplicate `d_H <= 2` + `SSIM >= 0,98`), `0` rò rỉ xuyên cả 5 fold. Fold 3 (`Train = 20.266`, `Val = 5.061`) làm tập phát triển chính.

## 2. Kết quả ứng viên hiện tại trên Validation Fold 3 (`5.061` ảnh, Single-view)

| Vai trò | Mã cấu hình | Backbone & Input | BalAcc | Macro-F1 | MalAUC | Spec@90 | BCN BalAcc | HAM BalAcc | ECE sau TS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline chính thức** | `A3 / C0` (`CE, LS=0`) | DenseNet-121, `384×384` | `64,31%` | **`63,83%`** | **`92,02%`** | `75,66%` | `53,75%` | `73,56%` | **`1,369%`** |
| **Ứng viên chính (Stage C)** | `C2` (`Sqrt WCE + LA 0,10`) | DenseNet-121, `384×384` | **`68,45%`** | `62,60%` | `90,97%` | `69,49%` | **`60,68%`** | `75,36%` | `2,636%` |
| **Mô hình chính thức dự kiến (Stage F)** | `F5b` (`E5 3-seed BestScore, TTA-4 LA 0,20`) | 3× Multi-scale DenseNet-121 + Meta 14D + Risk (`22,19M`) | **`72,97%`** | **`66,87%`** | **`93,16%`** *(Risk Head)* | **`80,90%`** *(Risk Head)* | **`67,46%`** | `75,46%` | **`1,695%`** *(Raw TS)* |
| **Đối chứng BalAcc cao nhất (Stage F)** | `F7` (`E4+E5 6-model BestScore, TTA-4 LA`) | 6× Multi-scale DenseNet-121 + Meta 14D (`44,37M`) | **`73,40%`** | `66,87%` | `93,46%` *(Cls-Sum)* | — | `66,39%` | **`78,43%`** | — |
| **Mô hình đơn đề xuất (Stage E)** | `E5_Proposed_Full` (`TTA-4, tau=0`) | Multi-scale DenseNet-121 + Meta 14D + Risk (`7,40M`) | `70,83%` *(Single LA `71,60%`)* | `63,03%` | `92,10%` *(Risk Head)* | `76,98%` *(Risk Head)* | `65,81%` | `72,28%` | `1,505%` |
| **Ứng viên chính (Stage D)** | `D1` (`RRC + Sqrt WCE, TTA4 LA 0,15`) | DenseNet-121, `384×384` | `70,52%` | `61,52%` | `91,20%` | `72,43%` | `67,33%` *(Single LA)* | `71,82%` | `1,808%` |
| **Đối chứng Calibration/Screening** | `D5` (`ReflectPad + Sqrt WCE, Single LA`) | DenseNet-121, `384×384` | `69,21%` | `60,33%` | `91,54%` | `74,45%` | `64,23%` | `71,58%` | **`1,549%`** |
| **Ứng viên thách thức (Stage C)** | `C5` (`Inv WCE, LS=0, TTA-4`) | DenseNet-121, `384×384` | `70,41%` | `61,52%` | `91,27%` | `74,39%` | `64,19%` | `74,66%` | `2,197%` |
| **Đối chứng hiệu chuẩn kém** | `C4` (`Inv WCE + LS 0,05`) | DenseNet-121, `384×384` | `69,12%` | `61,44%` | `89,80%` | `72,56%` | `60,61%` | `75,42%` | `15,054%` |

## 3. Giới hạn và Khuyến cáo sử dụng
- Mô hình chỉ phục vụ mục đích nghiên cứu học thuật và hỗ trợ sàng lọc tham khảo, **không thay thế chẩn đoán của bác sĩ da liễu**.
- Hiệu năng hiện tại mới đo trên Validation Fold 3 (8 lớp Closed-set, Image-only); khả năng tổng quát hóa trên Official Test 9 lớp (`UNK`) sẽ được cập nhật sau khi hoàn tất Notebook 05–07.
