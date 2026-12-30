# Nhật ký tiến độ nghiên cứu ML13 — ISIC 2019 Original

> Phiên bản cũ trên bộ Kaggle `224×224` (`D1–D5`) được lưu tại Git tag `legacy-kaggle-224-v5`.

## 1. Hoàn thành
- **Notebook 01 (`notebooks/01_EDA.ipynb`):** Khám phá toàn bộ `25.331` ảnh ISIC 2019 Original Training; phát hiện `50` cặp trùng `SHA-256` gồm `2` cặp (`4` ảnh) mâu thuẫn nhãn `MEL`/`NV`; hợp nhất `unified_group_id` (SHA-256 + `lesion_id` + near-duplicate `d_H <= 2` + `SSIM >= 0,98`); chia `5-fold StratifiedGroupKFold` (`0` rò rỉ xuyên cả 5 fold, Fold 3 = `20.266` Train / `5.061` Val).
- **Notebook 02 (`notebooks/02_Preprocessing.ipynb`):** Tách `5` module dùng chung vào `src/`, xuất `14` artifacts vào `artifacts/preprocessing/`, đạt `16/16` tiêu chí kiểm định thực chất; phát hiện và khắc phục lỗi fallback bất đối xứng của `RandomResizedCrop` trên ảnh không vuông (`600×450`, `1024×680`).
- **Notebook 03 (`notebooks/03_Baseline_Resolution.ipynb`):** Hoàn tất `A1–A7`; chốt baseline **`A3 Single (DenseNet-121, 384×384, bs=24)`** (`BalAcc = 64,31%`, `Macro-F1 = 63,83%`, `MalAUC = 92,02%`, `Latency GPU = 20,97 ms`).
- **Notebook 04 (`notebooks/04_Loss_Calibration.ipynb`):** Hoàn tất trọn vẹn `B0–B4`, ma trận 3×2 `C0–C5` và toàn bộ kiểm định `C6–C13`:
  - `C2_SqrtW_LS0` (`LA tau=0,10`): `BalAcc = 68,45%`, `Macro-F1 = 62,60%`, `Score = 65,53%`, `BCN = 60,68%`, `ECE sau TS = 2,636%` — chốt làm nền nghiên cứu chính cho Giai đoạn D.
  - `C5_InvW_LS0` (`TTA-4`): `BalAcc = 70,41%` (`95% CI: [66,14%; 74,86%]`), `Macro-F1 = 61,52%`, `Score = 65,97%`, `BCN = 64,19%`, `HAM = 74,66%`, `ECE sau TS = 2,197%`, `MalAUC = 91,27%`, `Spec@90 = 74,39%` — chốt làm ứng viên thách thức kiểm chứng tại `D6`.
  - Xác nhận `Inverse WCE` thuần (`C5`) hiệu chuẩn tốt (`ECE = 1,995%`), còn kết hợp `Inverse WCE + LS 0,05` (`C4`) gây sụp đổ hiệu chuẩn (`ECE = 15,054%`).

- **Notebook 05 (`notebooks/05_Augmentation.ipynb`):** Hoàn tất trọn vẹn `D0–D6` và kiểm định `D7–D13` (tổng `502,24` phút GPU, lưu song song `best_balacc.pt`, `best_score.pt`, `_last.pt`):
  - `D1_AUG1_RRC` (`R0 + AUG1 + RandomResizedCrop 0,80–1,00`, `Sqrt WCE LS=0`): đạt Single LA BalAcc **`70,69%`** (`95% CI: [66,48%; 74,03%]`), TTA-4 LA Score **`66,02%`** (`70,52% / 61,52%`), `MEL Recall = 67,59%` (`+14,23` điểm so với `C5 TTA-4`), và giảm Domain Gap `HAM − BCN` xuống **`4,49` điểm** (`BCN = 67,33%`; tại `tau = 0` giảm từ `15,56` xuống `6,24`). Chốt làm nền huấn luyện cho Giai đoạn E.
  - `D5_D3_ReflectPad`: dẫn đầu Stage D về hiệu chuẩn (`ECE = 1,549%`, `NLL = 0,6547`) và sàng lọc (`MalAUC = 91,83%`, `Spec@90 = 74,45%`).
  - Loại bỏ `ColorJitter` độc lập (`D2`), `RandomVignette` (`D4`) và `D6` (`D5 + Inverse WCE`).

- **Notebook 06 (`notebooks/06_Proposed_Model.ipynb`):** Hoàn tất trọn vẹn `E0, E0b, E1–E5, E17–E18` (`380,04` phút GPU) và kiểm toán `E6–E16`:
  - Chốt **`E5_Proposed_Full`** (`7,395M` tham số: `DenseNet-121` Multi-scale `384D` + Metadata `14D` MLP + Modality Dropout `25%` + Multi-task Risk Head `lambda=0,3`): đạt Single Raw `70,27% / 62,13%`, Single LA (`0,25`) **`71,60%`**, TTA-4 Raw **`70,83% / 63,03%`** (`Score = 66,93%`, `95% CI: [66,90%; 74,37%]`, `MEL Recall = 69,24%`, `DF Precision = 35,94%`, `BCN = 65,81%`, `HAM = 72,28%`, `ECE sau TS = 1,505%`).
  - Đối chứng `E17` (bỏ Multi-scale: Score tụt còn `64,97%`, `BCN = 60,66%`) và `E18` (bỏ Metadata: Score tụt còn `65,01%`, `Macro-F1 = 58,06%`, `MEL Recall = 56,56%`, `DF Precision = 15,19%`) khẳng định vai trò cân bằng của cả hai thành phần trong `E5`.
  - Chứng minh **Modality Dropout** giảm suy giảm khi mất `100%` metadata từ `-13,19` (`E2`) xuống `-5,39` (`E3`, giảm `59,14%`).
  - `E5 Risk Head (TTA-4)` đạt `MalAUC = 92,10%`, `Spec@90 = 76,98%` (`t* = 0,2132`), `Binary ECE = 2,280%` (Platt).

- **Notebook 07 — Giai đoạn F (`07_Robustness_CrossValidation_Ensemble.ipynb`):** Hoàn tất đa seed (`75, 42, 123`) cho `E5` & `E4`, Ensemble `F5–F7`, Bootstrap `F8/F8b`, Calibration `F9/F9b` và đo trực tiếp GPU Latency/Peak VRAM:
  - Chốt **`F5b_Ens_E5_3seed_BestScore`** (`3` model, `22,19M` tham số, `255,44 ms/ảnh`, `161,5 MB` Peak VRAM): **`BalAcc = 72,97%`**, **`Macro-F1 = 66,87%`**, **`Score = 69,92%`**, `MEL Recall = 68,80%`, `BCN = 67,46%`, `HAM = 75,46%` (`Gap = 8,00`), **`Risk Head AUC = 93,16%`**, **`Spec@90 = 80,90%`**, `ECE = 1,695%` (Raw) / `2,227%` (LA `0,20`), `Binary ECE = 1,529%` (Platt, `t* = 0,2671`).
  - Đối chứng `F7` (6 model `E4+E5`) đạt `73,40%` (`+0,43`, 95% CI `[-1,13; +2,27]`), chi phí gấp đôi.
  - Khẳng định tiêu chí `BestScore = (BalAcc + Macro-F1)/2` vượt `BestBal` trên cả `E5` và `E4`.

- **Notebook 07 — Giai đoạn G (`07_Robustness_CrossValidation_Ensemble.ipynb`):** Hoàn tất Grouped 5-Fold CV khóa cố định `ep = 7` (tắt Early Stopping, fit lại metadata/weights/priors riêng từng fold) và toàn bộ kiểm định `G1–G8` trên `25.327` ảnh OOF:
  - 4 Fold nội bộ (`0, 1, 2, 4`, loại Dev Fold 3): `TTA-4 LA 0,20 BalAcc = 65,09 ± 1,87%`, `Risk MalAUC = 93,15 ± 0,11%`, `Spec@90 = 78,70 ± 1,11%`.
  - Overall OOF (`25.327` ảnh): **`BalAcc = 66,24%`** (`95% CI: [64,28%; 68,09%]`, `LA − Raw = +0,91` có ý nghĩa thống kê `[+0,46; +1,40]`), `Macro-F1 = 61,15%`, **`Risk Head MalAUC = 92,75%`**, **`Spec@90 = 77,89%`** (vượt Class-Sum `+1,77` điểm), `ECE = 1,006%` (8 lớp LA) và `0,718%` (Risk Platt).

- **Notebook 08 (`08_Official_Test_Final_Evaluation.ipynb`):** Hoàn tất đánh giá độc lập trên **ISIC 2019 Official Test (`8.238` ảnh: `6.191` Known 8 lớp + `2.047` `UNK`)** với cấu hình khóa bất biến trước Test (`H1_locked_test_config.json`):
  - **`F5b` (Mô hình chính đã khóa):** Closed-set `BalAcc = 66,02%`, `Macro-F1 = 64,00%`, `Accuracy = 74,03%`, `MEL Recall = 73,47%`; Risk Head (`t* = 0,2671`) đạt `MalAUC = 92,54%`, `Sens = 91,13%`, `Spec = 74,60%`, `MEL Sens = 85,61%`, `Oracle Spec@90 = 77,97%` (`+2,30` so với `F5b Class-Sum`), `Binary ECE = 1,249%` (Platt khóa từ Val).
  - **`F6b` (Đối chứng `E4` 3-seed, không Risk Head):** đạt hiệu năng phân loại cao nhất `BalAcc = 69,55%`, `Macro-F1 = 67,07%`, `Score = 68,31%` (chỉ giảm `2,54` điểm so với Val `72,09%`); `F7` (6 model) đạt `69,56%`.
  - **`G 5-Fold Ensemble`:** `BalAcc = 66,50%` (khớp sát `66,24%` OOF), `Risk MalAUC = 92,65%`, `Sens = 93,24%`, `MEL Sens = 88,77%` tại ngưỡng khóa `t* = 0,2351`.
  - **OOD (`UNK`):** `Energy` đạt `AUROC = 78,96%`, `FPR@95 = 55,90%`; trực quan hóa `Grad-CAM` hoàn chỉnh cho 4 ca điển hình (`TP MEL`, `FN MEL->NV`, `FP NV->MEL`, `UNK`).

## 2. Bước hoàn thiện cuối cùng
- Cập nhật ứng dụng demo Streamlit (tích hợp `F5b` + Grad-CAM) và hoàn thiện báo cáo NCKH, slide trình bày & bộ câu hỏi vấn đáp.
