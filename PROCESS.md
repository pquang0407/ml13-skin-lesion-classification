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

## 2. Đang thực hiện & Kế hoạch tiếp theo
- Triển khai và chạy trên Colab **`05_Augmentation.ipynb`** (Giai đoạn D: `D0–D6` trên nền `C2_SqrtW_LS0` + kiểm chứng `D6` trên `C5`, lưu song song `best_balacc.pt` và `best_score.pt`).
- Xây dựng `06_Proposed_Model.ipynb` (Giai đoạn E: Multi-scale + Metadata 14D + Modality Dropout + Risk Head) và `07_Evaluation_XAI.ipynb` (Official Test + Grad-CAM).
