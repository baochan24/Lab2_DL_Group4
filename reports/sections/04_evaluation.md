# TV4 — Đánh giá và TensorBoard

## Quy trình lựa chọn và đánh giá

Nhóm so sánh các cấu hình bằng validation.
E5_cpu_1epoch được chọn với validation accuracy 92.10%
và validation loss 0.232135.

Checkpoint:
outputs/checkpoints/E5_cpu_1epoch/best_model.pth

Sau khi lựa chọn, checkpoint được nạp để đánh giá trên
10.000 ảnh test CIFAR-10. Evaluation dùng model.eval()
và torch.no_grad(), không cập nhật trọng số.

## Kết quả test

| Metric | Giá trị |
|---|---:|
| Test loss | 0.245938 |
| Accuracy | 0.918100 |
| Precision — weighted | 0.918185 |
| Recall — weighted | 0.918100 |
| F1-score — weighted | 0.917776 |

Test accuracy đạt 91.81%, thấp hơn validation accuracy
0.29 điểm phần trăm.

Các metric test được ghi lại từ output terminal đã làm tròn
đến 6 chữ số thập phân, sau đó lưu trong final_test của:
outputs/runs/E5_cpu_1epoch/metrics.json

Trường test_acc được dùng để cập nhật bảng tổng hợp.
Các lượt còn lại không có kết quả test chính thức.

## TensorBoard

TensorBoard đã hiển thị đủ năm lượt thực nghiệm với các tag:
- Loss/train
- Loss/val
- Accuracy/train
- Accuracy/val

Khi xem minh chứng, đặt smoothing = 0 và bỏ tùy chọn
Ignore outliers in chart scaling để thấy đầy đủ các điểm.

Mỗi lượt chỉ có một điểm tại step 1, tương ứng một epoch.
Biểu đồ dùng đối chiếu metrics giữa các lượt;
không đủ để phân tích xu hướng hội tụ qua nhiều epoch.
![TensorBoard của năm lượt thực nghiệm](reports/figures/tensorboard_comparison.png)
## Hạn chế

Chưa thực hiện confusion matrix hoặc phân tích lỗi theo lớp.
Precision, recall và F1 được báo cáo theo weighted average.

## Thực nghiệm bổ sung — Colab GPU, 10 epoch/model

Đợt CPU E1–E5 phía trên khảo sát hyperparameter trong ngân sách 1 epoch. Đợt Colab chạy mới từ ImageNet trên Tesla T4, fine-tune block cuối và classifier của VGG16/DenseNet121, cùng LR 0.0001, batch 32, seed 42, 10 epoch/model. Hai đợt được phân tích riêng; không dùng khác biệt kết quả để tách riêng tác động phần cứng hoặc số epoch.

| Model | Epoch chọn theo validation | Val accuracy | Val loss |
|---|---:|---:|---:|
| VGG16 | 7 | 92.22% | 0.292726 |
| DenseNet121 | 4 | 94.16% | 0.175117 |

**Monitoring:** VGG16 tiếp tục giảm train loss nhưng val loss tăng về cuối; val accuracy giảm còn 90.72% ở epoch 10. DenseNet121 có val loss thấp nhất ở epoch 4, sau đó tăng trong khi train loss giảm. Đây là dấu hiệu overfitting; chọn best checkpoint thay vì epoch cuối.

**Test:** DenseNet121 epoch 4 đạt accuracy **93.87%**, weighted F1 **0.938689**, loss **0.191831** trên 10.000 ảnh. Val cao hơn test 0.29 điểm phần trăm. Test này là đánh giá bổ sung sau đợt CPU đã xem test, không phải một holdout chưa từng được quan sát trong toàn bộ dự án.

**Nguồn:** history được trích từ stdout đã lưu trong notebook Colab. Test metrics được chép từ bảng output đã làm tròn; chưa có JSON gốc trên Drive. Confusion matrix là hình output thật, chưa có predictions để tính lại hoặc thống kê chính xác cặp lớp nhầm.
