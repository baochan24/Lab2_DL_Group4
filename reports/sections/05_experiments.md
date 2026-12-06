# 05. Thực nghiệm và hyperparameters

## 5.1. Mục đích

Nhóm thực hiện các so sánh:
- E1–E2: VGG16 và DenseNet121 với chiến lược classifier_only.
- E2–E3: learning rate 0.001 và 0.0001.
- E2–E4: batch size 32 và 64.
- E3–E5_cpu_1epoch: classifier_only và fine-tuning phần cuối.

## 5.2. Thiết lập chung

- Dataset: CIFAR-10.
- Chia dữ liệu: 45.000 ảnh train, 5.000 ảnh validation,
  10.000 ảnh test; seed 42.
- Ảnh đầu vào: 224 × 224; chuẩn hóa theo mean/std ImageNet.
- Optimizer: Adam; weight_decay = 0.0001.
- Loss: CrossEntropyLoss.
- Mỗi lượt thực nghiệm hoàn thành 1 epoch trên CPU.
- Chọn checkpoint theo validation accuracy cao nhất;
  nếu bằng nhau, ưu tiên validation loss thấp hơn.
- Tập test được dùng để đánh giá checkpoint đã chọn,
  không dùng để điều chỉnh hyperparameter hoặc chọn mô hình.

## 5.3. Cấu hình thực tế

| Run | Model | Strategy | Learning rate | Batch | Epoch |
|---|---|---|---:|---:|---:|
| E1_vgg16 | VGG16 | classifier_only | 0.001 | 32 | 1 |
| E2_densenet121 | DenseNet121 | classifier_only | 0.001 | 32 | 1 |
| E3_learning_rate | DenseNet121 | classifier_only | 0.0001 | 32 | 1 |
| E4_batch_size | DenseNet121 | classifier_only | 0.001 | 64 | 1 |
| E5_cpu_1epoch | DenseNet121 | finetune_last_layers | 0.0001 | 32 | 1 |

Với classifier_only, backbone bị đóng băng và toàn bộ classifier
được huấn luyện. VGG16 có 119.586.826 parameter được huấn luyện;
DenseNet121 có 10.250 parameter được huấn luyện.

E5 mở thêm features.denseblock4 và features.norm5, tổng cộng
2.170.378 parameter được huấn luyện.

E5_finetuning là cấu hình 10 epoch chưa có kết quả tương ứng;
không tính là một lượt thực nghiệm đã hoàn thành.

## 5.4. Kết quả thực đo

Nguồn: outputs/experiment_summary.csv.
Thời gian gồm training và validation theo phép đo của pipeline.

| Run | Val loss | Val accuracy | Test accuracy | Thời gian (giây) |
|---|---:|---:|---:|---:|
| E1_vgg16 | 0.524489 | 82.88% | Chưa đánh giá | 21929.01 |
| E2_densenet121 | 0.346216 | 87.84% | Chưa đánh giá | 5407.23 |
| E3_learning_rate | 0.577797 | 83.44% | Chưa đánh giá | 5329.62 |
| E4_batch_size | 0.367412 | 87.16% | Chưa đánh giá | 5499.97 |
| E5_cpu_1epoch | 0.232135 | 92.10% | 91.81% | 6135.23 |

## 5.5. Nhận xét trong phạm vi thực nghiệm

### Kiến trúc: E1 và E2

DenseNet121 đạt validation accuracy cao hơn VGG16
4.96 điểm phần trăm và có thời gian thực đo thấp hơn.

Đây là so sánh hai cấu hình classifier_only đã triển khai.
Hai kiến trúc có classifier và số parameter được huấn luyện
khác nhau; kết quả không tách riêng tác động của từng khác biệt.

### Learning rate: E2 và E3

Với classifier_only và một epoch, learning rate 0.001
đạt validation accuracy cao hơn 0.0001 là 4.40 điểm phần trăm.

Chưa đủ dữ liệu để kết luận learning rate nào tốt hơn
khi huấn luyện nhiều epoch.

### Batch size: E2 và E4

Batch 32 đạt validation accuracy cao hơn batch 64
0.68 điểm phần trăm.

Batch 64 mất thêm khoảng 92.74 giây trong hai lượt đo này,
nên không cải thiện thời gian thực đo.

Cùng một epoch, batch 32 có 1.407 bước cập nhật,
batch 64 có 704 bước cập nhật. Khác biệt này cần được
xét khi diễn giải kết quả.

### Chiến lược huấn luyện: E3 và E5_cpu_1epoch

Cùng learning rate 0.0001 và batch 32, fine-tuning phần cuối
đạt validation accuracy cao hơn classifier_only
8.66 điểm phần trăm.

E5_cpu_1epoch được chọn vì có validation accuracy cao nhất
trong năm lượt hoàn thành. Test accuracy sau lựa chọn là 91.81%.

## 5.6. Hạn chế

- Mỗi cấu hình chỉ chạy một epoch và một seed.
- Chưa đánh giá độ biến thiên giữa nhiều lần chạy.
- Chưa đủ dữ liệu để kết luận mô hình đã hội tụ.
- TensorBoard chỉ có một điểm mỗi chỉ số tại epoch 1;
  không suy luận đường cong học hay overshooting từ các điểm này.
- Thời gian đo trên máy cá nhân có thể chịu ảnh hưởng
  của tải hệ thống và điều kiện vận hành.
- Chưa thực hiện phân tích lỗi theo lớp hoặc confusion matrix.

## Thực nghiệm bổ sung — Colab GPU, 10 epoch/model

Đợt CPU E1–E5 phía trên khảo sát hyperparameter trong ngân sách 1 epoch. Đợt Colab chạy mới từ ImageNet trên Tesla T4, fine-tune block cuối và classifier của VGG16/DenseNet121, cùng LR 0.0001, batch 32, seed 42, 10 epoch/model. Hai đợt được phân tích riêng; không dùng khác biệt kết quả để tách riêng tác động phần cứng hoặc số epoch.

| Model | Epoch chọn theo validation | Val accuracy | Val loss |
|---|---:|---:|---:|
| VGG16 | 7 | 92.22% | 0.292726 |
| DenseNet121 | 4 | 94.16% | 0.175117 |

**Monitoring:** VGG16 tiếp tục giảm train loss nhưng val loss tăng về cuối; val accuracy giảm còn 90.72% ở epoch 10. DenseNet121 có val loss thấp nhất ở epoch 4, sau đó tăng trong khi train loss giảm. Đây là dấu hiệu overfitting; chọn best checkpoint thay vì epoch cuối.

**Test:** DenseNet121 epoch 4 đạt accuracy **93.87%**, weighted F1 **0.938689**, loss **0.191831** trên 10.000 ảnh. Val cao hơn test 0.29 điểm phần trăm. Test này là đánh giá bổ sung sau đợt CPU đã xem test, không phải một holdout chưa từng được quan sát trong toàn bộ dự án.

**Nguồn:** history được trích từ stdout đã lưu trong notebook Colab. Test metrics được chép từ bảng output đã làm tròn; chưa có JSON gốc trên Drive. Confusion matrix là hình output thật, chưa có predictions để tính lại hoặc thống kê chính xác cặp lớp nhầm.
