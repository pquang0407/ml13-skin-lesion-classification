# Model Card · D8
**ML13 · DenseNet-121 đa nhiệm · ISIC 2019**
[Notebook đánh giá](../notebooks/04_calibration_test_and_xai.ipynb) · [Cấu hình](../models/d8_config.json) · [Đối chứng E2](MODEL_CARD_E2.md)

## 1 · Phạm vi

Dành cho sinh viên, giảng viên và người nghiên cứu kiểm tra khả năng phân loại ảnh soi da. Đầu vào là ảnh RGB cùng tuổi, giới và vị trí tùy chọn. Ảnh điện thoại thông thường và ảnh ngoài miền không thuộc phạm vi đánh giá. Kết quả không thay thế bác sĩ, chẩn đoán mô bệnh học hay quyết định chăm sóc.

## 2 · Dữ liệu và thiết kế

ISIC 2019 tiền xử lý 224 × 224, Train / Val / Test lần lượt 20.308 / 2.448 / 2.575 ảnh. Không trùng mã tổn thương đã biết giữa các split. Ảnh thiếu mã được coi là cụm độc lập. Một tổn thương có thể có nhiều ảnh. Mã tổn thương không phải mã bệnh nhân.

D8 có 7.230.441 tham số. DenseNet-121 nối đặc trưng ảnh với MLP metadata. Huấn luyện bằng CE có trọng số và BCE với hệ số 0,3. Mask hướng dẫn vùng crop trên Train. Khi suy luận, trung bình logits bốn hướng, chia nhiệt độ trước Softmax hoặc Sigmoid. Nhiệt độ của đầu 8 lớp và nhị phân lần lượt 0,98912 và 0,94497.

## 3 · Ngưỡng và kết quả

P1 dùng tổng xác suất MEL, BCC, SCC và AK. Chọn ngưỡng tối đa hóa độ đặc hiệu với độ nhạy ít nhất 90% trên Val. Khi hòa lấy ngưỡng nhỏ hơn. Trên CPU, P1 = 0,280358 cho độ nhạy 90,17% và độ đặc hiệu 75,56% trên Val. Head và Blend là đối chứng bổ sung.

| Test | E2 | D8 Sum | CI 95% của D8 |
|---|---:|---:|---:|
| Accuracy | 72,00% | 69,05% | 65,95% – 72,11% |
| **Balanced Accuracy** | 50,04% | 55,03% | 48,79% – 62,66% |
| **Macro-F1** | 51,03% | 49,53% | 44,08% – 54,46% |
| AUC nhóm nguy cơ | 90,12% | 90,08% | 87,96% – 92,07% |
| Độ nhạy gộp | 88,95% | 88,74% | 85,18% – 91,76% |
| Độ nhạy chuyển khám MEL | 81,63% | 81,18% | 73,81% – 87,36% |
| Độ đặc hiệu | 70,79% | 70,79% | 66,96% – 74,49% |
| Tỷ lệ chuyển khám | 51,46% | 51,38% | 48,03% – 54,93% |

D8 gắn cờ 1.323 ảnh. Trong 108 ảnh nguy cơ bị bỏ sót có 83 MEL. Balanced Accuracy chưa đạt mốc kỳ vọng 65%. Độ nhạy P1 đạt 90% trên Val và dưới 90% trên Test. Khoảng tin cậy dùng bootstrap 2.000 lần trên 1.394 cụm. Test đã được dùng qua nhiều vòng, không phải tập xác nhận ngoài độc lập.

Log Colab trước đây cho T_cls 0,9890, T_risk 0,9445 và ngưỡng Sum 0,28076. BalAcc 55,03%, Macro-F1 49,46%, độ nhạy Sum 88,74%. Bảng trên được tính lại từ checkpoint trên CPU, không trộn ngưỡng giữa các lần chạy.

## 4 · Hạn chế

- DF và VASC chỉ có 22 và 26 ảnh Test. Cần xem [chỉ số từng lớp](tables/d8/classes.csv) và [nguồn ảnh](tables/d8/sources.csv).
- Trên **280 cặp ảnh**, Balanced Accuracy từ 55,59% ở ảnh tiền xử lý xuống 31,72% ở ảnh gốc. Độ nhạy P1 tương ứng là 88,14% và 70,34%. Đây là tập con ghép cặp, không phải toàn bộ Test.
- Khác biệt màu ảnh, thiết bị, mask tự động và thiếu thông tin về màu da giới hạn khả năng ngoại suy. Không suy diễn tính công bằng giữa các nhóm.
- Grad-CAM minh họa lớp dự đoán trên một ảnh không lật. Vùng sáng không phải ranh giới tổn thương. Bộ kiểm tra ngoài miền dùng MobileNetV3-Small riêng và có thể bỏ lọt ảnh lạ.
