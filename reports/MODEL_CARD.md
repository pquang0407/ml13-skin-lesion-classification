# Model Card — ML13 Skin Lesion Classification (ISIC 2019 Original)

> *Trạng thái:* **Đã hoàn tất toàn bộ quy trình nghiên cứu A–H và đánh giá độc lập trên ISIC 2019 Official Test (`8.238` ảnh).** Mô hình chính khóa trước Test **`F5b`** đạt `66,02%` BalAcc (`MEL Recall = 73,47%`, `Risk MalAUC = 92,54%`, `Sens = 91,13%`, `Spec = 74,60%`, `Binary ECE = 1,249%`); mô hình đối chứng **`F6b`** đạt `69,55%` BalAcc / `67,07%` Macro-F1; **`G 5-Fold`** đạt `66,50%` BalAcc / `92,65%` Risk AUC. Phiên bản thử nghiệm cũ trên bộ Kaggle `224×224` (`D1–D5`) được lưu tại Git tag `legacy-kaggle-224-v5`.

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

## 3. Kết quả chính thức trên ISIC 2019 Official Test (`6.191` ảnh Known 8 lớp + `2.047` ảnh `UNK`, cấu hình khóa trước Test)

| Vai trò | Mô hình | Closed-set BalAcc | Macro-F1 | MEL Recall | MalAUC | Spec@90 (Oracle) | Calibration (Locked) |
|---|---|---:|---:|---:|---:|---:|---|
| **Mô hình chính (khóa trước Test)** | `F5b` (`E5 3-seed, tau=0,20`) | **`66,02%`** | `64,00%` | **`73,47%`** | `92,54%` *(Risk)* | **`77,97%`** *(Risk)* | `8cls ECE = 3,506%`, **`Risk ECE = 1,249%`** |
| **Đối chứng phân loại cao nhất** | `F6b` (`E4 3-seed, tau=0,25`) | **`69,55%`** | **`67,07%`** | `69,56%` | `92,40%` *(Cls)* | `77,79%` *(Cls)* | — |
| **Đối chứng 5-Fold Ensemble** | `G_5Fold` (`E5 5-fold, tau=0,20`) | `66,50%` | `65,36%` | `72,49%` | **`92,65%`** *(Risk)* | `77,28%` *(Risk)* | `Sens = 93,24%`, `MEL Sens = 88,77%` (`t*=0,2351`) |

## 4. Giới hạn và Khuyến cáo sử dụng
- Mô hình chỉ phục vụ mục đích nghiên cứu học thuật và hỗ trợ sàng lọc tham khảo, **không thay thế chẩn đoán của bác sĩ da liễu** (vẫn còn `191` ca `MEL` bỏ sót ở `F5b` và `149` ca ở `G 5-Fold` trên `1.327` ca `MEL` của Official Test).
- Phát hiện ngoài phân phối (`UNK`, `2.047` ảnh) bằng `Energy` mới đạt `AUROC = 78,96%` (`FPR@95 = 55,90%`), cần tiếp tục nghiên cứu riêng cho bài toán Open-set 9 lớp.
