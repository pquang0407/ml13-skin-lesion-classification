<div align="center">

# ML13 · Phân loại tổn thương da
**DenseNet-121 đa nhiệm cho ảnh soi da và sàng lọc chuyển khám**

![Dataset](https://img.shields.io/badge/ISIC_2019-25.331_ảnh-145371?style=flat-square)
![Classes](https://img.shields.io/badge/Phân_loại-8_lớp-087F78?style=flat-square)
![Network](https://img.shields.io/badge/D8-7.230.441_tham_số-5345A0?style=flat-square)
![Framework](https://img.shields.io/badge/PyTorch-TTA_4-D05C32?style=flat-square)

[Kiến trúc](#kien-truc) · [Thực nghiệm](#thi-nghiem) · [Kết quả Test](#ket-qua) · [Chạy trên máy](#chay) · [Tiến độ](PROCESS.md)

Nguyễn Văn Phú Quang (MSSV: 2451267575) · Lê Quang Huy (MSSV: 2451267572)

</div>

> [!CAUTION]
> Bản demo học thuật chỉ dành cho ảnh soi da. Chưa kiểm định lâm sàng. Điểm dưới ngưỡng không loại trừ bệnh. Không dùng ứng dụng để tự chẩn đoán hay quyết định điều trị.

## Câu hỏi nghiên cứu

Một CNN dùng chung đặc trưng cho hai nhiệm vụ có thể giữ được khả năng phân loại của tổ hợp ba mạng đến đâu? **D8 giảm 85,84% số tham số phân loại so với E2**. Trên Test, Balanced Accuracy thay đổi **+4,99 điểm phần trăm** và Macro-F1 thay đổi **-1,50 điểm phần trăm**. Số tham số không đo trực tiếp tốc độ suy luận.

| Ảnh Train | Ảnh Validation | Ảnh Test | Cụm dùng cho bootstrap Test |
|---:|---:|---:|---:|
| 20.308 | 2.448 | 2.575 | 1.394 |

Giữ nguyên cách chia của [ISIC 2019 Preprocessed, Leakage-Free Split](https://www.kaggle.com/datasets/sudarsan007r/isic-2019-preprocessed-leakage-free-split). Không có `lesion_id` đã biết xuất hiện ở hai tập. Toàn bộ dữ liệu có 2.084 ảnh thiếu mã. Mỗi ảnh thiếu mã được coi là một cụm riêng, nên chưa loại trừ được trùng tổn thương trong nhóm này.

<a id="kien-truc"></a>
## 01 · Một backbone, hai đầu ra

```mermaid
flowchart TB
    A["Ảnh RGB · 224 × 224"] --> B["DenseNet-121 · ImageNet"]
    M["Mask · chỉ trên Train"] -.->|Hướng dẫn crop| A
    B --> C["Global average pooling · 1.024"]
    D["Tuổi · giới · vị trí"] --> E["Mã hóa 14 chiều · fit trên Train"]
    E --> F["MLP · 64 → 32"]
    C --> G["Ghép đặc trưng · 1.056 → 256"]
    F --> G
    G --> H["Đầu phân loại · 8 logits"]
    G --> I["Đầu nguy cơ · 1 logit"]
    H --> J["TTA-4 → T_cls → Softmax"]
    I --> K["TTA-4 → T_risk → Sigmoid"]
    J --> L["Top 3 lớp"]
    H --> X["Grad-CAM · ảnh không lật"]
    J --> N["Sum · MEL + BCC + SCC + AK"]
    N --> O{"Sum ≥ ngưỡng P1?"}
    O -->|Có| P["Bật cờ chuyển khám"]
    O -->|Không| Q["Dưới ngưỡng"]
    K --> R["Đối chứng Head và Blend"]
    N -.-> R
    classDef image fill:#e5f3fa,stroke:#367da5,color:#123952
    classDef meta fill:#f0edff,stroke:#7865b4,color:#30235f
    classDef core fill:#114d58,stroke:#114d58,color:#ffffff
    classDef rule fill:#def7ed,stroke:#148569,color:#103e33
    classDef flag fill:#fff1db,stroke:#ca7830,color:#623809
    class A,B,C,M image
    class D,E,F,I,K,R meta
    class G core
    class H,J,L,N,O,Q,X rule
    class P flag
```

**Huấn luyện.** D8 tối ưu `Weighted CE + 0,3 × BCE`. Trọng số lớp tỉ lệ nghịch căn bậc hai tần suất Train. Đầu nhị phân học nhãn gộp suy ra từ tám lớp. Khi huấn luyện, 25% lượt lấy mẫu được thay metadata bằng vector Unknown. Không sử dụng mask để suy luận.

**Chuyển khám.** Lấy trung bình logits của ảnh gốc và ba phép lật, chia cho nhiệt độ rồi mới tính xác suất. Theo đề ML13, điểm chính là tổng xác suất **MEL, BCC, SCC, AK**. Nhóm còn lại gồm **NV, BKL, DF, VASC**. Head dùng đầu nhị phân, Blend lấy trung bình Head và Sum. Hai phương án này chỉ để đối chiếu.

<details>
<summary><b>Số tham số của D8 và E2</b></summary>

| Khối D8 | Tham số |
|---|---:|
| DenseNet-121 đã bỏ classifier ImageNet | 6.953.856 |
| MLP metadata | 3.168 |
| Tầng chung | 271.104 |
| Phân loại 8 lớp | 2.056 |
| Nguy cơ nhị phân | 257 |
| **Tổng D8** | **7.230.441** |

E2 gồm EfficientNet-B0 A1 (4.017.796), ResNet-50 B1 (23.524.424) và ResNet-50 kết hợp metadata D1 (23.527.848). Trung bình logits theo trọng số 0,15 / 0,35 / 0,50. **Tổng E2 là 51.070.068**. Không cộng bộ phát hiện ảnh ngoài miền độc lập, bộ đệm BatchNorm hay nhân số tham số theo TTA. Mã D1 ở notebook 03 và D1 ở 03c chỉ hai lần chạy khác nhau.

</details>

<a id="thi-nghiem"></a>
## 02 · Từ baseline đến DenseNet đa nhiệm

| Validation | Balanced Accuracy | Macro-F1 | Câu hỏi |
|---|---:|---:|---|
| Lớp đa số NV | 12,50% | 8,60% | Accuracy có bị chi phối bởi NV? |
| Metadata + HistGradientBoosting | 29,00% | 20,28% | Tuổi, giới tính và vị trí cung cấp bao nhiêu thông tin? |
| MobileNetV3-Small đóng băng + Logistic cân bằng | 52,34% | 39,92% | Đặc trưng ảnh cố định làm được gì? |
| Ảnh + metadata + Logistic cân bằng | 52,95% | 41,66% | Thêm metadata có giúp ích? |
| E2 · 3 CNN | 59,36% | 61,22% | Mức đối chứng sau fine-tuning |
| D8 · 1 CNN | 61,88% | 57,64% | Hiệu quả khi chia sẻ đặc trưng |

**Kiểm tra rò rỉ.** Trong [thực nghiệm 5-fold trên Train](reports/tables/t02c_leakage_experiment.csv), chia ngẫu nhiên theo ảnh cho Balanced Accuracy 54,21% với trung bình 1.835,4 mã tổn thương trùng mỗi fold. Chia theo tổn thương cho 48,38% với 0 mã trùng. Chênh lệch là **5,83 điểm phần trăm**.

![Balanced Accuracy và Macro-F1 của baseline và các biến thể DenseNet](reports/figures/d8_validation.svg)

Các điểm Validation trong phần này lấy từ lượt train Colab. Khi chạy lại checkpoint D8 trên CPU, Balanced Accuracy là **61,81%**, Macro-F1 **57,56%**. Bảng Test bên dưới dùng riêng lần chạy CPU.

### Đối chứng 2 × 2 trên Validation

Cả bốn cấu hình đều dùng metadata, đầu nhị phân và CE có trọng số. Mỗi ô ghi **Balanced Accuracy / Macro-F1**.

| Đặc trưng | Crop thông thường | Crop có mask hướng dẫn |
|---|---:|---:|
| Tầng cuối | D4 · 62,15 / 58,72% | **D8 · 61,88 / 57,64%** |
| Ba tầng DenseBlock | D5 · 60,31 / 59,55% | D6 · 61,62 / 60,10% |

D4 có Balanced Accuracy cao nhất. D6 có điểm trung bình hai chỉ số cao nhất trong bốn cấu hình. D8 dùng riêng tầng cuối để kiểm tra tác động của crop có mask khi bỏ nhánh đa mức. Kết quả một seed và khác biệt phạm vi crop chưa đủ để kết luận mask luôn có lợi.

**Ngân sách D8.** Seed 75, batch 32, AdamW. Đóng băng backbone 3 epoch, sau đó fine-tune tối đa 20 epoch. Learning rate backbone `5e-5`, các tầng còn lại `3e-4`. Early stopping theo Balanced Accuracy Val với patience 6. Lần chạy Colab dừng tại epoch 14, dùng checkpoint epoch 8, thời gian 27,96 phút. [Xem D1–D8 và log](notebooks/03c_densenet_multiscale_multitask.ipynb).

<a id="ket-qua"></a>
## 03 · Kết quả trên 2.575 ảnh Test

**P1 · Sum** được chọn trên Validation bằng cách tối đa hóa độ đặc hiệu với điều kiện độ nhạy ≥ 90%. Khi hòa, lấy ngưỡng nhỏ hơn. Lần chạy CPU dùng `T_cls = 0,98912`, `T_risk = 0,94497`, ngưỡng **0,280358**. Trên Validation, độ nhạy đạt **90,17%** và độ đặc hiệu đạt **75,56%**.

| Chỉ số | E2 | D8 | Khoảng tin cậy 95% của D8 |
|---|---:|---:|---:|
| Accuracy | 72,00% | 69,05% | 65,95% – 72,11% |
| **Balanced Accuracy** | 50,04% | 55,03% | 48,79% – 62,66% |
| **Macro-F1** | 51,03% | 49,53% | 44,08% – 54,46% |
| AUC nhóm nguy cơ | 90,12% | 90,08% | 87,96% – 92,07% |
| Độ nhạy gộp | 88,95% | 88,74% | 85,18% – 91,76% |
| Độ nhạy chuyển khám MEL | 81,63% | 81,18% | 73,81% – 87,36% |
| Độ đặc hiệu | 70,79% | 70,79% | 66,96% – 74,49% |
| Tỷ lệ chuyển khám | 51,46% | 51,38% | 48,03% – 54,93% |

D8 gắn cờ **1.323/2.575 ảnh**, bỏ sót **108** ảnh thuộc nhóm nguy cơ, trong đó **83 MEL**. Recall phân loại MEL chỉ tính dự đoán đúng lớp MEL, còn độ nhạy chuyển khám MEL tính mọi ảnh MEL vượt ngưỡng.

> [!IMPORTANT]
> Balanced Accuracy chưa đạt mốc kỳ vọng 65%. Độ nhạy P1 đạt 90% trên Val và dưới 90% trên Test. Test đã được xem trong nhiều vòng nghiên cứu. Khoảng tin cậy lấy từ 2.000 bootstrap theo cụm tổn thương với cấu hình cố định. So sánh này chưa chứng minh chênh lệch có ý nghĩa thống kê.

[So sánh E2–D8](reports/tables/d8/comparison.csv) · [Từng lớp](reports/tables/d8/classes.csv) · [Ma trận nhầm lẫn](reports/tables/d8/confusion.csv) · [P1–P4](reports/tables/d8/policies.csv) · [Theo nguồn](reports/tables/d8/sources.csv) · [30 ca sai](reports/tables/d8/errors30.csv)

### Ba kết quả cần giải thích

- **Lớp hiếm.** DF có 22 ảnh, Recall 31,82%. SCC đạt Recall 60,00% nhưng Precision chỉ 21,62%. Phát hiện thêm lớp hiếm có thể đi kèm nhiều dự đoán nhầm.
- **Nguồn ảnh.** Tỷ lệ gắn cờ là 73,33% ở BCN và 28,34% ở HAM. Cần xem cùng tỷ lệ bệnh và khác biệt nguồn, không quy toàn bộ chênh lệch cho thiết bị.
- **Độ bền.** Trên **280 cặp ảnh**, Balanced Accuracy từ 55,59% ở ảnh tiền xử lý xuống 31,72% ở ảnh gốc. Độ nhạy P1 tương ứng là 88,14% và 70,34%. Đây là tập con ghép cặp, không phải toàn bộ Test. [Đối chiếu ảnh gốc](reports/tables/d8/raw_pairs.csv) · [Thiếu metadata](reports/tables/d8/metadata.csv)

Chính sách P2 được đặt riêng trên Validation. Trên Test, P2 đánh dấu 1.560 ảnh và bỏ sót 50 ảnh nguy cơ, so với 1.323 và 108 ở P1. P1 vẫn là kết quả chính.

<a id="chay"></a>
## 04 · Chạy trên máy

1. Tải bộ dữ liệu từ Kaggle theo liên kết đầu trang. Đặt `archive/` cùng cấp thư mục repo, bên trong có `labels.csv`, `images/` và `masks/`.
2. Dùng Python 3.12 trong môi trường riêng với [cấu hình gợi ý cho CPU](requirements-ml13.txt).
3. Huấn luyện D8 bằng 03c hoặc sử dụng checkpoint đúng với [cấu hình D8](models/d8_config.json). Trọng số và dữ liệu không được lưu trong Git.

```bash
python -m pip install -r requirements-ml13.txt
python data/verify_dataset.py --data_dir ../archive
python -m pytest -q
```

| Thứ tự | Notebook | Nội dung |
|---|---|---|
| 01 | [EDA](notebooks/01_eda_and_plan.ipynb) | Lệch lớp, nguồn ảnh, dữ liệu thiếu và embedding |
| 02 | [Baseline](notebooks/02_baselines_and_features.ipynb) | Metadata, ROI, ảnh toàn cảnh, leakage và quy mô từng model |
| 03 | [CNN đối chứng](notebooks/03_cnn_finetuning.ipynb) | So sánh sampler, loss, LR, augmentation và các nhánh E2 |
| 03c | [DenseNet-121](notebooks/03c_densenet_multiscale_multitask.ipynb) | Huấn luyện D1–D8, số tham số và đối chứng |
| 04 | [Đánh giá D8](notebooks/04_calibration_test_and_xai.ipynb) | Calibration, ngưỡng, bootstrap, Grad-CAM và ảnh gốc |
| 04b | [Bản đối chứng E2](notebooks/04b_E2_reference.ipynb) | Quy trình cũ và các phân tích bổ sung của E2 |

Chạy 03c từ đầu trên Colab sẽ cần GPU và thời gian cho cả 8 biến thể. Khi đã có checkpoint D8, có thể chuyển thẳng đến 04.

Từ Colab, chép `ML13_outputs/v4_densenet_mt/checkpoints/D8_densenet121_mt_maskcrop.pt` vào `models/v4_densenet_private/checkpoints/`. Có thể đặt `ML13_D8` trỏ đến thư mục cha của `checkpoints/` và `ML13_DATA` trỏ tới `archive/` cho notebook 04. Chạy 04 để tạo cấu hình và các bảng từ checkpoint. Nếu thay nội dung ảnh hay cách tiền xử lý, bỏ cache `cpu_eval/` cũ trước khi chạy lại.

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/04_calibration_test_and_xai.ipynb
python -m streamlit run app/app.py
```

<details>
<summary><b>Đối chứng E2 và ảnh gốc</b></summary>

Để tái lập E2, dùng [thư mục trọng số E2 của dự án](https://drive.google.com/drive/folders/1QRLbncZHxJTV4wFal_bZSiaHNtYhEYZR) hoặc huấn luyện bằng 03. Đặt checkpoint A1, B1, D1 và logits Validation vào `models/`. Các lệnh sau phục vụ **E2**. D8 dùng lại danh sách mã ảnh trong [manifest](reports/tables/t04i_raw_sample_manifest.csv) để ghép đúng cặp.

```bash
python src/run_test_inference.py --archive_dir ../archive --models_dir models
python src/eval_raw_isic_images.py --archive_dir ../archive --models_dir models --n_samples 300
```

Nếu không có bộ ảnh JPEG gốc trong `archive/raw_test_sample_300/`, notebook 04 bỏ qua phần mở rộng và vẫn đánh giá tập đã tiền xử lý.

</details>

## 05 · Phạm vi sử dụng

Streamlit hiển thị ba lớp có xác suất cao nhất, Grad-CAM và cờ chuyển khám. Một MobileNetV3-Small độc lập kiểm tra ảnh ngoài miền dựa trên độ tương đồng với các mẫu Train. Cảnh báo này không bảo đảm ảnh hợp lệ. Lần đầu chạy có thể cần mạng để tải trọng số torchvision.

Dữ liệu ISIC 2019 đến từ nhiều nguồn với khác biệt thiết bị, màu ảnh và tần suất bệnh. Không đủ thông tin để xác nhận kết quả đồng đều giữa các màu da. Khi tái sử dụng dữ liệu, xem điều kiện cấp phép và ghi nguồn của bộ dữ liệu gốc.

[Model Card D8](reports/MODEL_CARD.md) · [Model Card E2](reports/MODEL_CARD_E2.md) · [Mã suy luận](src/densenet_multitask.py) · [Ứng dụng](app/app.py)
