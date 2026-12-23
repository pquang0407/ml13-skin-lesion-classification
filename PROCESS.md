# ML13 · Nhật ký tiến độ
**Nguyễn Văn Phú Quang · 2451267575 · Lê Quang Huy · 2451267572**
[README](README.md) · [Báo cáo Tuần 1–3](reports/Bao_cao_ML13_Tuan1_den_Tuan3.docx) · [Slide Tuần 3](reports/Slide_ML13_Tuan3.pptx) · [Model Card](reports/MODEL_CARD.md) · [Kiến trúc và log D1–D8](notebooks/03c_densenet_multiscale_multitask.ipynb)

## Nội dung báo cáo tuần 1–3

| Tuần | Câu hỏi | Minh chứng có thể mở khi báo cáo |
|---|---|---|
| 1 · Dữ liệu | Vì sao không chia ngẫu nhiên từng ảnh? | [01](notebooks/01_eda_and_plan.ipynb) · phân bố theo nguồn, 10 ảnh mỗi lớp, nhiều ảnh cùng tổn thương, ảnh minh họa và embedding |
| 2 · Đặc trưng | Metadata, vùng cắt và ảnh đầy đủ đóng góp gì? | [02](notebooks/02_baselines_and_features.ipynb) · baseline, ROI, bảng tham số, [thí nghiệm leakage](reports/tables/t02c_leakage_experiment.csv) |
| 3 · Mô hình | Một backbone có thể phục vụ hai nhiệm vụ tới mức nào? | [03](notebooks/03_cnn_finetuning.ipynb) · hai kiến trúc CNN, [03c](notebooks/03c_densenet_multiscale_multitask.ipynb) · D1–D8, loss đa nhiệm và ma trận 2 × 2 |

**Số cần nhớ.** Trong 5-fold Train, chia theo ảnh cho 54,21% Balanced Accuracy, chia theo tổn thương cho 48,38%. Với D8, 276.585 tham số học ở giai đoạn đầu và 7.230.441 sau khi mở backbone. D8 nhỏ hơn E2 43.839.627 tham số (giảm 85,84%). Tổng ngân sách huấn luyện ghi nhận của 2 nhánh CNN chính là 15 lượt trong 321,70 phút (74,86 phút ở 03; 246,84 phút ở 03c). Sự khác biệt về kích thước chưa xác nhận thời gian chạy.

## Đối chiếu bảy bước trong đề ML13

| Bước | Đã thực hiện | Nơi kiểm tra |
|---|---|---|
| 1 · EDA | Thống kê lớp, split và nguồn, điều tra tín hiệu liên quan thiết bị, nhận xét MEL/NV/BKL | 01 |
| 2 · Tiền xử lý | Giữ split, kiểm tra giao mã, fit metadata trên Train, chuẩn hóa ImageNet, so sánh weighted loss và sampler | 02, 03, 03c |
| 3 · Đặc trưng | Metadata, Logistic trên embedding, kết hợp ảnh và dữ liệu bảng, đối chứng cắt ROI | 02 |
| 4 · Phát triển | EfficientNet-B0, ResNet-50 và DenseNet-121, hai giai đoạn, early stopping theo BalAcc, ngân sách, TTA-4 | [Log CNN](reports/tables/t03_cnn_runs_log.csv), [log DenseNet](reports/tables/d8/validation_runs.csv) |
| 5 · Đánh giá | Calibration, ngưỡng Sum trên Val, BalAcc, Macro-F1, ROC-AUC, ma trận, bootstrap, nguồn ảnh | [04](notebooks/04_calibration_test_and_xai.ipynb) và [bảng D8](reports/tables/d8) |
| 6 · Ứng dụng | D8 và E2 dùng checkpoint riêng, metadata tùy chọn, top 3, cảnh báo OOD, Grad-CAM | [Streamlit](app/app.py) |
| 7 · Kết luận | 30 ca sai ở các cụm khác nhau, ưu tiên MEL → NV/BKL, đo vùng chú ý, giới hạn màu da và nguồn | [30 ca](reports/tables/d8/errors30.csv), [Model Card](reports/MODEL_CARD.md) |

## Quyết định và giới hạn

- Giữ E2 và [04b](notebooks/04b_E2_reference.ipynb) làm mốc đối chứng. D8 là phương án CNN đơn đang nghiên cứu. Không kết luận D8 thắng mọi thước đo.
- Đề yêu cầu Sum. Head và Blend chỉ bổ sung. Cấu hình CPU dùng ngưỡng 0,280358 từ Val. Kết quả CPU và bản Colab dùng ngưỡng 0,28076 được tách biệt trong Model Card.
- Balanced Accuracy chưa đạt mốc kỳ vọng 65%. Độ nhạy P1 đạt 90% trên Val và dưới 90% trên Test. Tập Test đã được xem ở nhiều giai đoạn. Nghiên cứu tiếp theo cần giới hạn lựa chọn trong Train và Val, kiểm chứng độc lập trước khi kết luận về khả năng tổng quát.
- Hướng mở rộng đã chọn là thử ảnh gốc. Mask dùng để hướng dẫn augmentation, không phải mô hình phân đoạn U-Net.
- Cần rà soát bằng mắt dấu hiệu thước đo, mực hay lông trên các ca sai. Không suy diễn nguyên nhân từ heatmap hoặc độ nét đơn lẻ.
- Trước khi nộp cuối kỳ, kiểm tra đủ báo cáo cuối, slide, mã nguồn, hướng dẫn dữ liệu, notebook, checkpoint có quyền truy cập, ứng dụng và README. Không coi checkpoint trong máy là tệp đã phát hành trên GitHub.
