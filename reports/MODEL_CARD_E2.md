> **Đối chứng E2.** Các chỉ số và ngưỡng trong tài liệu này chỉ áp dụng cho E2. D8 dùng [cấu hình và kết quả riêng](MODEL_CARD.md). Tập Test đã được dùng trong nhiều vòng nghiên cứu.

# Model Card — ML13 Skin Lesion Classification & Clinical Referral Triage

## 1. Thông tin tổng quan (Model Details)
* **Tên hệ thống:** `ML13 — E2 Calibrated Multimodal Skin Lesion Triage`
* **Phiên bản:** `v1.0` (khóa tại Mốc 4, `models/locked_deployment_config.json`)
* **Sinh viên thực hiện:** Nguyễn Văn Phú Quang (`MSSV: 2451267575`)
* **Kiến trúc:** Weighted Logits Ensemble gồm 3 mạng CNN tinh chỉnh 2 giai đoạn + TTA-4:
  * `15%` `EfficientNet-B0` (Smooth Class-Weighted Cross-Entropy)
  * `35%` `ResNet-50` (Smooth Class-Weighted Cross-Entropy)
  * `50%` `Multimodal ResNet-50 + Metadata MLP` (ảnh `224x224` kết hợp `14` đặc trưng lâm sàng: tuổi + cờ thiếu tuổi, giới tính, vị trí giải phẫu)
* **Hiệu chuẩn xác suất:** Temperature Scaling ($T^* = 1.0927$, `fit` duy nhất trên `Val`).
* **Đầu ra:** Xác suất 8 lớp tổn thương da (`AK, BCC, BKL, DF, MEL, NV, SCC, VASC`) và xác suất chuyển khám nhóm ác tính/tiền ung thư $p_{\text{mal}} = p_{\text{AK}} + p_{\text{BCC}} + p_{\text{MEL}} + p_{\text{SCC}}$.

---

## 2. Mục đích sử dụng & Phạm vi áp dụng (Intended Use)
* **Mục đích:** Công cụ nghiên cứu học thuật mô phỏng hỗ trợ sàng lọc tuyến cơ sở để **ưu tiên chuyển khám bác sĩ chuyên khoa da liễu** dựa trên ảnh **soi da (dermoscopy)** và thông tin bệnh án cơ bản.
* **KHÔNG dùng cho:**
  * Ảnh chụp bằng camera điện thoại thông thường (không qua kính soi da dermatoscope).
  * Chẩn đoán xác định thay thế bác sĩ chuyên khoa hoặc sinh thiết mô bệnh học.
  * Tự quyết định loại trừ ung thư ở bệnh nhân có biểu hiện lâm sàng nghi ngờ.

---

## 3. Dữ liệu huấn luyện & Đánh giá (Dataset & Leakage Audit)
* **Nguồn dữ liệu:** `ISIC 2019 Preprocessed, Leakage-Free Split` (tổng hợp từ `BCN_20000`, `HAM10000`, `MSK`), giấy phép học thuật **CC BY-NC 4.0**.
* **Phân chia cố định theo `lesion_id`:** `Train = 20,308` (`80.17%`) | `Val = 2,448` (`9.66%`) | `Test = 2,575` (`10.17%`).
* **Kiểm chứng rò rỉ:** `0` `lesion_id` trùng giữa 3 tập trên `11,847` tổn thương có mã định danh. `2,084` ảnh thiếu mã (`No_ID`) đã được kiểm tra `dHash 64-bit` (`0` ảnh trùng tuyệt đối, `7` ảnh `1.68%` gần trùng `Hamming <= 4`). Thí nghiệm 5-fold đối chứng trên `Train` chứng minh chia ngẫu nhiên theo ảnh làm trùng `1,835.4` `lesion_id`/fold và thổi phồng giả tạo `Balanced Accuracy` thêm `+5.83` điểm `%`.

---

## 4. Hiệu năng chính thức trên tập `Test` (`n = 2,575`, chấm đúng 1 lần duy nhất)

### 4.1. Chỉ số tổng hợp (Chính sách chính thức `P1`: `t* = 0.29822`, Bootstrap `2,000` lần theo `lesion_id`)
| Thước đo | Ước lượng điểm (`Test`) | Khoảng tin cậy `95% CI` |
| :--- | :---: | :---: |
| **Accuracy (8 lớp)** | `72.00%` | `[69.05%, 74.73%]` |
| **Balanced Accuracy (8 lớp)** | `50.04%` | `[44.14%, 57.29%]` |
| **Macro-F1 (8 lớp)** | `51.03%` | `[44.91%, 56.83%]` |
| **Macro ROC-AUC (8 lớp OvR)** | **`0.9244`** | — *(xem bảng 4.1b)* |
| **Malignant ROC-AUC** | **`0.9012`** | **`[0.8793, 0.9210]`** |
| **Sensitivity chuyển khám gộp (`P1`)** | `88.95%` | `[85.83%, 91.87%]` |
| **Sensitivity riêng `MEL` (`P1`)** | `81.63%` | `[75.18%, 87.05%]` |
| **Specificity (`P1`)** | `70.79%` | `[67.31%, 74.33%]` |
| **Tỷ lệ chuyển khám (`P1`)** | `51.46%` (`1,325 / 2,575`) | `[48.05%, 54.59%]` |

### 4.1b. ROC-AUC One-vs-Rest, Recall & Số cụm `lesion_id` từng lớp trên `Test` (`t04e_test_per_class_auc.csv`)
| Lớp | Số ảnh `Test` | Số cụm `lesion_id`* | `Val Recall` | `Test Recall` | Đóng góp mức giảm `BalAcc` | `Test F1` | **`Test ROC-AUC (OvR)`** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AK`** | `85` | `29` | `33.33%` | `27.06%` | `-0.78%` | `0.2771` | **`0.9152`** |
| **`BCC`** | `393` | `145` | `74.63%` | `72.01%` | `-0.33%` | `0.6953` | **`0.9498`** |
| **`BKL`** | `261` | `153` | `49.60%` | `43.30%` | `-0.79%` | `0.4641` | **`0.8675`** |
| **`DF`** | `22` | `13` | `45.16%` | `31.82%` | `-1.67%` | `0.3415` | **`0.9531`** |
| **`MEL`** | `441` | `159` | `58.81%` | `61.00%` | `+0.27%` | `0.6086` | **`0.8773`** |
| **`NV`** | `1,307` | `867` | `88.55%` | `86.69%` | `-0.23%` | `0.8636` | **`0.9398`** |
| **`SCC`** | `40` | `16` | `46.77%` | `40.00%` | `-0.85%` | `0.3441` | **`0.9345`** |
| **`VASC`** | `26` | `12` | `78.05%` | `38.46%` | **`-4.95%`** | `0.4878` | **`0.9581`** |
| **Trung bình (`Macro`)** | `2,575` | — | `59.36%` | `50.04%` | **`-9.32%`** | `0.5103` | **`0.9244`** |

*\*Ảnh thiếu `lesion_id` (`No_ID`) được tính mỗi ảnh là một cụm độc lập. Riêng `VASC` (`12` cụm) và `DF` (`13` cụm) chiếm **`71.0%`** tổng mức giảm `Balanced Accuracy` từ `Val` sang `Test`.*

### 4.1c. Thực nghiệm hậu kiểm Logit Adjustment (Menon et al., ICLR 2021 — chọn $\tau$ duy nhất trên `Val`)
| Cấu hình giải mã 8 lớp | $\tau$ (chọn trên `Val`) | `Val BalAcc` | `Val Macro-F1` | `Test BalAcc` | `Test Macro-F1` | `Test Mal AUC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1_Locked_Argmax` (Chính thức)** | `0.00` | `59.36%` | `61.22%` | `50.04%` | `51.03%` | `0.9012` |
| `v2a_LogitAdj_Balanced` (Hậu kiểm) | `0.30` | `63.46%` | `61.08%` | **`52.65%`** | `50.80%` | `0.9012` |
| `v2b_LogitAdj_MaxValBalAcc` (Hậu kiểm) | `0.76` | **`65.05%`** | `55.48%` | **`53.32%`** | `45.99%` | `0.9012` |

### 4.2. So sánh 4 chính sách ngưỡng chuyển khám đã khóa trên `Val` áp dụng lên `Test`
| Chính sách | Điều kiện thiết kế trên `Val` | Ngưỡng `t*` | `Test Sens gộp` | `Test Sens MEL` | `Test Spec` | Tỷ lệ chuyển khám | Bỏ sót tổng / `MEL` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1** | `Sens gộp >= 90%` (Chính thức) | `0.29822` | `88.95%` | `81.63%` | `70.79%` | `51.46%` | `106` / `81` |
| **P2** | `Sens gộp & MEL >= 90%` (Ưu tiên `MEL`) | `0.21332` | `92.70%` | `87.53%` | `62.81%` | `57.86%` | `70` / `55` |
| **P3** | `Sens gộp >= 95%` (An toàn cao) | `0.19022` | `94.37%` | **`90.02%`** | `59.78%` | `60.39%` | `54` / `44` |
| **P4** | `MEL >= 95%` (Bảo vệ tối đa) | `0.15332` | `95.52%` | `92.29%` | `53.47%` | `64.78%` | `43` / `34` |

### 4.3. Hiệu năng theo nguồn thu thập ảnh (`Domain Shift` tại `P1` trên `Test`)
| Nguồn ảnh | `n_Test` (`n_Mal`) | `Balanced Acc` | `Sensitivity P1 (95% CI)` | `Specificity P1 (95% CI)` | Tỷ lệ chuyển khám |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`BCN`** | `1,290` (`728`) | `45.28%` | `90.93% [0.872, 0.947]` | `51.60% [0.449, 0.596]` | `72.40%` |
| **`HAM`** | `995` (`179`) | `52.01%` | `84.92% [0.782, 0.905]` | `82.11% [0.788, 0.848]` | `29.95%` |
| **`MSK`** | `79` (`23`) | `66.45%` | `82.61% [0.667, 0.967]` | `75.00% [0.636, 0.865]` | `41.77%` |
| **`No_ID`** | `211` (`29`) | `68.21%` | `68.97% [0.522, 0.855]` | `78.02% [0.715, 0.840]` | `28.44%` |

### 4.4. Kiểm định hành vi mô hình khóa: Phản thực Metadata, Công bằng giới tính, Thiếu Metadata & OOD (`t04g`, `t04h`)
* **Phản thực Metadata trên toàn bộ `2,575` ảnh `Test` (TTA-4 chính xác):**
  * Đổi vị trí thành **`palms/soles`** (giữ nguyên ảnh) làm `P(MEL)` tăng trung bình **`+5.84` điểm `%`**, đổi nhãn **`11.50%`** ảnh và đổi quyết định chuyển khám `P1` trên **`4.78%`** ảnh — lượng hóa trực tiếp độ nhạy với tương quan vị trí từ nguồn `BCN`.
  * **Độ nhạy theo tuổi:** So với gốc, đổi sang `Age_25` làm lật chuyển khám `10.10%` và `Age_75` làm lật `8.39%`; so sánh **trực tiếp `Age_25` vs `Age_75`** tạo chênh lệch `P(Mal)` trung bình **`11.73` điểm `%`**, đổi nhãn **`20.54%`** và đổi quyết định chuyển khám **`17.63%`**.
  * **Giới tính:** Ít nhạy với thao tác thay đổi trường giới tính trong kịch bản phản thực (`FlipRef <= 0.82%`). Trên phân nhóm thực tế của `Test` (`P1`): nhóm nữ (`n = 1,215`) đạt `Sens = 90.09%`, `FNR = 9.91%`, `Spec = 73.59%`; nhóm nam (`n = 1,309`) đạt `Sens = 87.95%`, `FNR = 12.05%`, `Spec = 67.82%`.
* **Stress Test thiếu hoàn toàn Metadata (`All_Unknown`):** `Mal AUC` giữ vững ở **`0.8929`** (chỉ giảm `0.0083`), nhưng tại ngưỡng cố định `P1`, `Sensitivity` giảm từ `88.95%` xuống **`84.36%` — bỏ sót thêm `44` ca thuộc nhóm mục tiêu (`FN: 106 -> 150`)**, làm đổi nhãn `341` ảnh và đổi chuyển khám `197` ảnh (`168` mất chuyển khám, `29` thêm). Kết quả cho thấy mô hình còn nhạy khi thiếu bệnh án; việc bổ sung *Modality Dropout* là giả thuyết cải thiện cần được kiểm chứng đối chứng trong nghiên cứu tiếp theo.
* **Kiểm định định lượng bộ phát hiện OOD cố định (`MobileNetV3-Small`, 64 prototype):** Trên `2,448` ảnh soi da `Val` vs **đúng `100` ảnh ngoài miền cố định** (7 nhóm đồ họa/tài liệu/nhiễu), đạt **`AUROC = 1.0000`** (`100.00%` TPR tại `p1% = 0.7845`). Tỷ lệ từ chối nhầm ảnh soi da hợp lệ tại `p1%` là **`1.02%`** trên `Val` và **`2.50%`** trên tập **`Test` độc lập (`280` ảnh)** *(chưa kiểm định trên ảnh da chụp bằng điện thoại thông thường)*.

### 4.5. Thí nghiệm điểm thưởng: Đánh giá trên `280` ảnh gốc ISIC 2019 chưa tiền xử lý (`t04i_raw_vs_preprocessed_test.csv`)
| Đầu vào (`280/300` ảnh tải thành công, `275` cụm `lesion_id`; độ phân giải gốc trung vị `600×450`, TB `~768×678`) | `BalAcc` | `Macro-F1` | `Mal AUC` | `Sens P1` | `Sens MEL` | `Spec P1` | `ECE` | `OOD Reject p1%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Preprocessed_224` (Kaggle)** | `52.86%` | `56.79%` | `0.8997` | `88.14%` | `85.71%` | `76.54%` | `0.0821` | `2.50%` |
| **`Raw_Original_ISIC` (Chưa tiền xử lý)** | **`30.97%`** | **`32.88%`** | `0.8842` | **`53.39%`** | **`50.00%`** | `93.21%` | **`0.2941`** | **`57.86%`** |

* **Phạm vi mẫu & Kiểm định Bootstrap ghép cặp `5,000` lần (`275` cụm `lesion_id`):** Mẫu phân tầng tăng đại diện các lớp hiếm (`HAM = 168`, `BCN = 111`, `MSK = 1`, không có `No_ID`; `20/300` ảnh tải thất bại), mọi kết luận giới hạn trong phạm vi mẫu `280` ảnh này. Khi chuyển sang ảnh gốc, `Sensitivity P1` giảm **`-34.75` điểm `%`** (`95% CI` nằm hoàn toàn âm, không chứa `0`), **bỏ sót thêm `41` ca ác tính (`FN: 14 -> 55`; `MEL` bỏ sót `6 -> 21`)**, `42.50%` ảnh đổi nhãn và `26.43%` lật chuyển khám (`71` mất chuyển khám, `3` thêm) dù `Mal AUC` giữ `0.8842`.
* **Phân rã 3 trạng thái OOD loại trừ lẫn nhau trên `280` ảnh gốc:** **`Từ chối (Reject)` = `162` (`57.86%`)**, **`Chỉ cảnh báo (Borderline)` = `77` (`27.50%`)**, **`Chấp nhận (In-domain)` = `41` (`14.64%`)** (tổng gắn cờ `85.36%`; `50/55 = 90.91%` ca bị `P1` bỏ sót trên ảnh gốc cũng nằm trong nhóm bị OOD gắn cờ — phản ánh khả năng phát hiện sai lệch tiền xử lý đầu vào chứ không phải cơ chế bắt lỗi chọn lọc).

---

## 5. Giới hạn, Rủi ro & Phân tích lỗi (Limitations & Ethical Considerations)
1. **Chênh lệch nhân khẩu học & màu da:** Dữ liệu ISIC 2019 chủ yếu thu thập tại châu Âu, Úc và Bắc Mỹ (nhóm da sáng Fitzpatrick I–III); **chưa được kiểm định trên làn da châu Á hoặc da sẫm màu**.
2. **Độ bất định ở các lớp hiếm:** `DF` (`22` ảnh test, Recall `31.82%`), `VASC` (`26` ảnh test, Recall `38.46%`) và `AK` (`85` ảnh test, Recall `27.06%`) có cỡ mẫu nhỏ và độ biến động cao giữa `Val` và `Test`.
3. **Domain Shift & Artifact góc đen (`BCN`):** Phân tích Grad-CAM định lượng trên nhánh `D1` (50% trọng số `E2`) cho thấy `AttentionLift` (`AttentionInsideMask / MaskRatio`) trên `30` ca đúng đạt **`2.519x`** so với **`1.609x`** trên `30` ca sai; riêng `4` ca lỗi artifact `BCN` (góc đen TB `30.1%`), tỷ lệ chú ý nằm trong mặt nạ (`AttentionInsideMask`) tụt xuống chỉ còn **`14.7%`** (so với `44.6%` trên `HAM` và `42.4%` trên nhóm dự đoán đúng).
4. **Rủi ro bỏ sót `MEL -> NV`:** Các ca Melanoma giai đoạn sớm có hình thái giống nốt ruồi lành tính (`NV`) là nguyên nhân bỏ sót nghiêm trọng nhất (`0/8` ca trong nhóm mẫu phân tích được chuyển khám ở `P1`). Cần cân nhắc chính sách `P2`/`P3` trong môi trường sàng lọc ưu tiên an toàn.
