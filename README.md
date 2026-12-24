<div align="center">

# ML13 · Phân loại tổn thương da

**Từ ảnh soi da và thông tin người bệnh đến dự đoán 8 lớp và gợi ý chuyển khám**

![Python](https://img.shields.io/badge/Python-3.12-245490?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-2.3.0-C34125?style=flat-square) ![CNN](https://img.shields.io/badge/DenseNet--121-D1_→_D5-087F78?style=flat-square) ![Dataset](https://img.shields.io/badge/ISIC_2019-25.331_ảnh-5747A8?style=flat-square)

[Kiến trúc](#kien-truc) · [Thực nghiệm](#thu-nghiem) · [Kết quả Test](#ket-qua) · [Chạy demo](#demo) · [Tái lập](#tai-lap)

[Báo cáo tuần 1–3](reports/Bao_cao_ML13_Tuan1_den_Tuan3.docx) · [Slide tuần 3](reports/Slide_ML13_Tuan3.pptx) · [Model Card](reports/MODEL_CARD.md)

</div>

**Nguyễn Văn Phú Quang** · 2451267575 &nbsp; / &nbsp; **Lê Quang Huy** · 2451267572<br>
S27-66TTNT · Trường Đại học Thủy Lợi (Phân hiệu)

## Hai câu hỏi từ cùng một ảnh

| Phân loại 8 lớp | Sàng lọc chuyển khám |
| :--- | :--- |
| Ảnh phù hợp nhất với lớp nào trong **AK, BCC, BKL, DF, MEL, NV, SCC, VASC**? | Tổng xác suất của **AK, BCC, MEL, SCC** có đạt ngưỡng chuyển khám đã chọn trên Validation? |
| Đánh giá bằng Balanced Accuracy và Macro-F1 để mỗi lớp có trọng số ngang nhau. | Theo dõi độ nhạy, độ đặc hiệu, số ảnh bỏ sót và tỷ lệ chuyển khám. |

**D5 Accurate** là cấu hình báo cáo. Trên 2.575 ảnh Test nội bộ, mô hình đạt **56,08% Balanced Accuracy** và **89,16% độ nhạy ở ngưỡng P1**. Bản Fast dùng cùng ba bộ trọng số và chạy nhanh hơn khoảng 4 lần trên NVIDIA L4.

> [!IMPORTANT]
> Đây là dự án học thuật. Nhóm nguy cơ được định nghĩa theo quy ước của bài toán. Kết quả chỉ phục vụ thực nghiệm, không dùng để chẩn đoán hoặc quyết định điều trị.

<a id="kien-truc"></a>
## Kiến trúc · Bên trong một mạng D4

D4 đọc ảnh ở ba độ sâu của DenseNet-121. Mỗi tầng đóng góp 128 đặc trưng. Sau khi ghép với 32 đặc trưng từ tuổi, giới và vị trí tổn thương, mạng dùng chung một vector 416 chiều cho hai nhiệm vụ.

```mermaid
flowchart TB
    subgraph VIS["01 · Nhánh ảnh"]
        direction TB
        IMG("Ảnh RGB · 224 × 224") --> BB["DenseNet-121"]
        MASK["Mask khi huấn luyện"] -.->|Hướng dẫn crop| IMG
        BB --> B2["Block 2 · 512 kênh"]
        BB --> B3["Block 3 · 1.024 kênh"]
        BB --> B4["Block 4 · 1.024 kênh"]
        B2 --> P2["GAP → 128"]
        B3 --> P3["GAP → 128"]
        B4 --> P4["GAP → 128"]
        P2 & P3 & P4 --> V["Ghép đa tầng · 384"]
    end
    subgraph META["02 · Nhánh thông tin"]
        direction TB
        M("Tuổi · Giới · Vị trí") --> E["Mã hóa · 14"]
        E --> MLP["MLP · 14 → 64 → 32"]
    end
    V & MLP --> F["Ghép hai nhánh · 416"]
    F --> H["Tầng chung · 256"]
    H --> C("Phân loại · 8 logits")
    H --> R("Nguy cơ · 1 logit")
    classDef image fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    classDef meta fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef shared fill:#123454,stroke:#123454,color:#FFFFFF
    classDef out fill:#CCFBF1,stroke:#0D9488,color:#134E4A
    class IMG,BB,B2,B3,B4,P2,P3,P4,V image
    class M,E,MLP meta
    class F,H shared
    class C,R out
```

- **Crop theo mask** ưu tiên vùng cắt giữ ít nhất 90% số pixel thuộc mask hợp lệ. Khi mask thiếu hoặc quá nhỏ, mã huấn luyện dùng crop ngẫu nhiên. App chỉ cần ảnh RGB và metadata tùy chọn.
- **GAP** lấy trung bình trên không gian cho từng kênh. Ba phép chiếu riêng đưa đầu ra của các block về cùng kích thước.
- **Modality dropout** thay toàn bộ metadata bằng vector biểu diễn thông tin thiếu với xác suất 25% khi huấn luyện.
- **Học đa nhiệm** kết hợp Weighted Cross-Entropy có label smoothing 0,05 và BCE cho nhánh nguy cơ với trọng số 0,3.

[Mã kiến trúc](src/densenet_multitask.py) · [Huấn luyện](src/train_densenet.py) · [Số tham số từng khối](reports/tables/t03_d1_d5_param_breakdown.csv)

### D5 kết hợp ba lần huấn luyện D4

```mermaid
flowchart TB
    X("Fast · 1 góc nhìn mỗi mạng<br/>Accurate · 4 góc nhìn mỗi mạng")
    X --> A["D4 · seed 75"]
    X --> B["D4 · seed 42"]
    X --> C["D4 · seed 123"]
    A & B & C --> Z["Trung bình logits 8 lớp<br/>qua các góc nhìn và ba mạng"]
    Z --> L["Điều chỉnh theo tần suất lớp<br/>τ = 0,20"]
    Z --> T["Hiệu chuẩn nhiệt độ<br/>softmax theo T*"]
    L --> Y("Chọn lớp có điểm cao nhất")
    T --> S["Cộng xác suất<br/>AK + BCC + MEL + SCC"]
    S --> Q("So với ngưỡng P1–P4")
    classDef net fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef pool fill:#123454,stroke:#123454,color:#FFFFFF
    classDef cls fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef risk fill:#CCFBF1,stroke:#0D9488,color:#134E4A
    class A,B,C net
    class Z pool
    class L,Y cls
    class T,S,Q risk
```

**Vì sao nhãn dự đoán và gợi ý chuyển khám có thể khác nhau?** Nhãn dựa vào điểm cao nhất sau điều chỉnh tần suất lớp. Điểm chuyển khám cộng xác suất đã hiệu chuẩn của bốn lớp nguy cơ từ logits gốc. Nhánh nhị phân hỗ trợ huấn luyện, còn [app](app/app.py) dùng tổng xác suất này khi suy luận.

Fast dùng ảnh gốc. Accurate thêm ba phiên bản lật ngang, lật dọc và lật cả hai chiều (TTA-4). Mỗi chế độ có [nhiệt độ và ngưỡng riêng](models/locked_deployment_config.json).

<a id="thu-nghiem"></a>
## Thực nghiệm · Từ D1 đến D5

Bộ [ISIC 2019 đã tiền xử lý](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split) có **25.331 ảnh** kích thước 224 × 224. Nhóm giữ nguyên cách chia của bộ dữ liệu và kiểm tra các `lesion_id` có sẵn để tránh trùng tổn thương giữa các tập.

| Train | Validation | Test nội bộ |
| :--- | :--- | :--- |
| 20.308 ảnh | 2.448 ảnh | 2.575 ảnh |
| Học trọng số và thống kê đầu vào | Chọn cấu hình, hiệu chuẩn và đặt ngưỡng | Đánh giá cấu hình đã khóa |

### So sánh trên Validation

| Cấu hình | Thay đổi | Tham số | τ | BalAcc | Macro-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| D1 | DenseNet-121 lấy đặc trưng tầng cuối, metadata và hai đầu ra | 7,23 M | 0 | 62,15% | 58,72% |
| D2 | D1 + crop theo mask | 7,23 M | 0 | 61,88% | 57,64% |
| D3 | D2 + ghép đặc trưng ba tầng | 7,40 M | 0 | 61,62% | 60,10% |
| D4 | D3 + label smoothing 0,05 | 7,40 M | 0 | 63,71% | 60,34% |
| D4 điều chỉnh | Cùng trọng số D4, điều chỉnh logits | 7,40 M | 0,20 | 66,57% | 59,30% |
| D5 Fast | Ba mạng D4, mỗi mạng một góc nhìn | 22,19 M | 0,20 | 66,67% | 60,34% |
| **D5 Accurate** | **Ba mạng D4, mỗi mạng bốn góc nhìn** | **22,19 M** | **0,20** | **68,49%** | **61,48%** |

D1–D4 đều dùng TTA-4 trong bảng. Điều chỉnh logits trên D4 tăng BalAcc **2,86 điểm phần trăm** nhưng giảm Macro-F1 **1,04 điểm**. Khi giữ nguyên τ và TTA-4, D5 Accurate cải thiện cả hai chỉ số so với D4 đã điều chỉnh.

[Bảng Validation đầy đủ](reports/tables/t03_d1_d5_validation_summary.csv) · [Khảo sát τ](reports/tables/t03_d5_tau_sweep_val.csv)

<a id="ket-qua"></a>
## Kết quả · Test nội bộ

| Chỉ số | D5 Accurate · báo cáo | D5 Fast · demo |
| :--- | ---: | ---: |
| Accuracy | **69,75%** | 69,32% |
| Balanced Accuracy | 56,08% | **56,45%** |
| Khoảng tin cậy 95% của BalAcc | 50,15–63,54% | 50,77–63,68% |
| Macro-F1 | **49,40%** | 49,17% |
| Macro ROC-AUC | 0,9223 | 0,9195 |
| ROC-AUC nhóm nguy cơ | 0,9029 | 0,9007 |
| Nhiệt độ T* | 0,7155 | 0,7355 |
| Ngưỡng P1 | 0,26710 | 0,25646 |
| Độ nhạy P1 | 89,16% | **90,30%** |
| Độ nhạy với MEL tại P1 | 83,22% | **85,71%** |
| Độ đặc hiệu P1 | **73,14%** | 72,09% |
| Tỷ lệ chuyển khám | 50,06% | 51,15% |
| Ảnh nguy cơ bị bỏ sót / trong đó MEL | 104 / 74 | 93 / 63 |
| Lượt chạy mạng mỗi ảnh | 12 | 3 |
| Độ trễ mỗi ảnh · NVIDIA L4, batch 1 | 253,34 ms | **62,81 ms** |

**Giới hạn tổng quát hóa.** BalAcc của Accurate giảm 12,41 điểm phần trăm từ Validation sang Test, chưa đạt mục tiêu 65% trên Test. Trên hai nguồn có đủ tám lớp, BalAcc đạt 60,15% ở HAM và 48,32% ở BCN. Chênh lệch này cần được phân tích thêm trước khi kết luận về nguyên nhân.

**Ngưỡng P1** được chọn với mục tiêu độ nhạy 90% trên Validation. Trên Test, Accurate thấp hơn mục tiêu 0,84 điểm phần trăm. Fast bỏ sót ít hơn 11 ảnh nguy cơ và có tỷ lệ chuyển khám cao hơn 1,09 điểm phần trăm.

![Ma trận nhầm lẫn D5 Accurate trên Test, phân loại 8 lớp và chuyển khám P1](reports/figures/f09_d5_test_cm_8x8_2x2.png)

<details>
<summary><strong>Đọc kết quả và kiểm tra sai số</strong></summary>

- Các chỉ số dùng logits đã lưu. Khoảng tin cậy được tính bằng 2.000 lần bootstrap theo nhóm tổn thương. Tập Test này đã được xem trong các vòng thực nghiệm trước.
- Khi thiếu toàn bộ metadata, BalAcc của Accurate giảm từ 56,08% xuống 54,64%. Số ảnh nguy cơ bị bỏ sót tăng từ 104 lên 111.
- Grad-CAM trong app minh họa mạng D4 seed 75 trên ảnh gốc. Bản đồ này chỉ phản ánh một thành viên của D5.

[So sánh D1–D5](reports/tables/t04_d1_d5_test_comparison.csv) · [Các chế độ và dữ liệu thiếu](reports/tables/t04_d5_test_modes_and_stress.csv) · [Bootstrap](reports/tables/t04_d5_test_bootstrap_ci.csv) · [Theo nguồn](reports/tables/t04c_d5_test_domain_shift.csv) · [Theo lớp](reports/tables/t04e_d5_test_per_class.csv) · [P1–P4](reports/tables/t04b_d5_test_policies.csv) · [30 ảnh dự đoán sai](reports/tables/t04f_d5_top30_errors_test.csv)

![Grad-CAM trên 30 ảnh dự đoán sai](reports/figures/f10_d5_gradcam_top30_errors.png)

</details>

<a id="demo"></a>
## Chạy demo Streamlit

### 1. Tạo môi trường

Chạy tại thư mục gốc của kho mã với Python 3.12. Ví dụ trên Windows PowerShell dùng môi trường riêng để giữ đúng cặp PyTorch 2.3.0 và NumPy 1.26.4.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ml13.txt
```

### 2. Chuẩn bị trọng số

Tải ba tệp từ [thư mục checkpoint trên Google Drive](https://drive.google.com/drive/folders/1x-ZnzauuqPRwh0HuDmcPufV-6we_4zNH) (có thể cần quyền truy cập). Đặt chúng vào `models/densenet_d1_d5/checkpoints/` và đổi tên theo bảng. Các tên dài là mã thí nghiệm gốc trên Colab.

| Tệp trên Drive | Tên cục bộ |
| :--- | :--- |
| `D14_D6_densenet121_wce_ls005_s75.pt` | `D4_s75.pt` |
| `D16a_D14_densenet121_wce_ls005_s42.pt` | `D4_s42.pt` |
| `D16b_D14_densenet121_wce_ls005_s123.pt` | `D4_s123.pt` |

### 3. Mở ứng dụng

```powershell
python -m streamlit run app/app.py
```

Tải ảnh lên, nhập thông tin nếu có và chọn Fast hoặc Accurate. App hiển thị nhãn dự đoán, điểm nguy cơ, Grad-CAM và trạng thái kiểm tra ảnh ngoài phân phối khi có mô hình OOD.

<a id="tai-lap"></a>
## Tái lập thực nghiệm

```powershell
python data/download_data.py --out_dir ../archive
python data/verify_dataset.py --data_dir ../archive
python -m pytest -q tests
python -m jupyter notebook
```

| Notebook | Nội dung |
| :--- | :--- |
| [01 · Khám phá dữ liệu](notebooks/01_eda_and_plan.ipynb) | Phân bố lớp và nguồn ảnh, ảnh gần trùng, viền đen và đặc trưng ảnh |
| [02 · Mô hình cơ sở](notebooks/02_baselines_and_features.ipynb) | So sánh đặc trưng và đánh giá ảnh hưởng của rò rỉ dữ liệu |
| [03 · Tinh chỉnh CNN](notebooks/03_cnn_finetuning.ipynb) | D1–D5, tham số và Validation. Đặt `RUN_TRAINING = True` để bật huấn luyện |
| [04 · Đánh giá và giải thích](notebooks/04_calibration_test_and_xai.ipynb) | Hiệu chuẩn, ngưỡng chuyển khám, Test, bootstrap và phân tích lỗi |

Các [logits tham chiếu](models/densenet_d1_d5/logits) có sẵn trong Git. Để kiểm tra suy luận từ checkpoint, ghi kết quả vào tệp riêng rồi đối chiếu với bản tham chiếu trước khi cập nhật bảng. Lệnh thứ hai tạo lại bảng và hình Grad-CAM từ logits tham chiếu, đồng thời ghi đè hai đầu ra tương ứng trong `reports/`.

```powershell
python src/run_test_inference.py --out-npz models/densenet_d1_d5/logits/local_d5_check.npz
python src/audit_d5_errors.py
```
