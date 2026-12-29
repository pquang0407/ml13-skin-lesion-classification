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

## 2. Đang thực hiện & Kế hoạch tiếp theo
- Triển khai và chạy trên Colab **`06_Proposed_Model.ipynb`** (Giai đoạn E: `E0–E5` trên nền `D1` — Multi-scale Fusion 384D + Metadata 14D MLP + Modality Dropout + Multi-task Risk Head `L_WCE + 0,3 * L_BCE`).
- Kiểm chứng đa fold/đa seed và xây dựng `07_Evaluation_XAI.ipynb` (Official Test 8/9 lớp + Grad-CAM + Streamlit).
