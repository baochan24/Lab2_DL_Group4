# Báo cáo Lab 2 — Pre-trained Neural Network Architectures
**Nhóm 4 · CIFAR-10 · VGG16 và DenseNet121**

## 1. Mục tiêu và kết quả chính

Bài lab thực hành sử dụng mô hình pretrained từ `torchvision.models`, thay classifier cho CIFAR-10, đóng băng hoặc fine-tune các lớp, điều chỉnh learning rate và batch size, theo dõi TensorBoard và đánh giá checkpoint đã chọn.

Nhóm hoàn thành hai đợt thực nghiệm:

| Đợt | Nội dung | Mục đích |
|---|---|---|
| CPU | E1–E5, mỗi cấu hình 1 epoch | Khảo sát kiến trúc, LR, batch size và classifier-only/fine-tuning |
| Colab Tesla T4 | VGG16 và DenseNet121, mỗi model 10 epoch | Quan sát đường học, chọn checkpoint và đánh giá đầu ra |

Kết quả bổ sung chính là **DenseNet121 epoch 4**, validation accuracy **94,16%**, test accuracy **93,87%**, weighted F1 **0,938689** trên 10.000 ảnh. Hai đợt được báo cáo riêng vì khác số epoch, thiết bị và chiến lược ở một số cấu hình; không dùng chênh lệch giữa chúng để suy ra riêng tác động phần cứng hoặc hyperparameter.

## 2. Dữ liệu và tiền xử lý

CIFAR-10 gồm 60.000 ảnh RGB 32 × 32, thuộc 10 lớp: airplane, automobile, bird, cat, deer, dog, frog, horse, ship và truck.

| Tập | Số ảnh | Vai trò |
|---|---:|---|
| Train | 45.000 | Cập nhật trọng số |
| Validation | 5.000 | So sánh cấu hình, chọn epoch/checkpoint |
| Test | 10.000 | Đánh giá checkpoint đã lựa chọn |

Train/validation lấy từ 50.000 ảnh train gốc bằng phép chia ngẫu nhiên seed 42, không phân tầng. Code CPU dùng `random_split`; Colab dùng `torch.randperm` với generator seed 42 rồi lấy 45.000/5.000 chỉ số. Tập test giữ nguyên từ CIFAR-10.

Code tiền xử lý trong `src/data.py` và notebook Colab:

```python
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(224, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
])
```

Validation/test chỉ resize, chuyển tensor và normalize; không augmentation ngẫu nhiên. Resize giúp dùng thống nhất đầu vào pretrained, không tạo thêm chi tiết ảnh gốc. Mean/std lấy theo ImageNet. DataLoader trả ảnh `[B, 3, 224, 224]` và nhãn `[B]`; chỉ train được shuffle.

![Ảnh CIFAR-10](figures/cifar10_samples.png)

## 3. Nạp pretrained và thay đổi mô hình

### 3.1. Classifier 10 lớp

VGG16 gồm các khối convolution/pooling và classifier nhiều lớp fully connected. DenseNet121 sử dụng dense connections để tái sử dụng feature maps. Cả hai lấy weights ImageNet và thay đầu ra từ 1.000 thành 10 lớp:

```python
vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
vgg.classifier[-1] = nn.Linear(vgg.classifier[-1].in_features, 10)
dense = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
dense.classifier = nn.Linear(dense.classifier.in_features, 10)
```

Đầu ra là raw logits `[B,10]`. Không thêm Softmax trước CrossEntropyLoss. Khi suy luận, `logits.argmax(1)` xác định lớp dự đoán.

### 3.2. Các chiến lược đã thực hiện

| Cấu hình | Tổng tham số | Tham số được học | Phạm vi cập nhật |
|---|---:|---:|---|
| VGG16 CPU classifier-only | 134.301.514 | 119.586.826 | Toàn bộ classifier |
| DenseNet121 classifier-only | 6.964.106 | 10.250 | Classifier |
| DenseNet121 fine-tuning CPU/Colab | 6.964.106 | 2.170.378 | denseblock4, norm5 và classifier |
| VGG16 Colab fine-tuning | 134.301.514 | 126.666.250 | Convolution block cuối và toàn bộ classifier |

CPU thực hiện trong `src/models.py`: đóng băng toàn bộ model, mở classifier, rồi mở thêm các prefix được chọn khi fine-tuning. Prefix không hợp lệ phải báo lỗi. Colab VGG16 mở `features.24`, `features.26`, `features.28` và `classifier`; DenseNet121 mở `features.denseblock4`, `features.norm5`, `classifier`.

```python
for name, parameter in model.named_parameters():
    parameter.requires_grad = name.startswith(prefixes)
optimizer = torch.optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=learning_rate, weight_decay=1e-4,
)
```

Các BatchNorm bị freeze được giữ ở `eval()` sau khi gọi `model.train()` để không cập nhật running statistics. BatchNorm thuộc block fine-tune tiếp tục học. Dropout bật khi train và tắt khi validation/test.

## 4. Training, validation và checkpoint

CPU sử dụng `main.py`, `src/train.py` và config YAML. Colab sử dụng notebook độc lập `notebooks/Lab2_Colab_10epochs.ipynb`. Cả hai dùng Adam, CrossEntropyLoss và weight decay 0,0001.

```python
optimizer.zero_grad(set_to_none=True)
logits = model(images)
loss = nn.functional.cross_entropy(logits, labels)
loss.backward()
optimizer.step()
```

Đây là trình tự cập nhật cơ bản. Colab thực hiện forward/loss bằng mixed precision `torch.autocast`, backward/step qua `torch.amp.GradScaler` để tận dụng GPU. Validation dùng `model.eval()` và không tính gradient. Loss trung bình được tính theo số ảnh, tránh lệch do batch cuối nhỏ hơn.

Sau mỗi epoch, lưu train/validation loss và accuracy. Quy tắc chọn checkpoint là validation accuracy cao nhất; nếu bằng nhau chọn validation loss thấp hơn. Vì vậy epoch cuối chưa chắc là checkpoint được đánh giá test.

Colab lưu `best.pth`, `last.pth`, history và TensorBoard trên Google Drive. `last.pth` chứa model, optimizer, scaler và trạng thái RNG để tiếp tục từ epoch đã hoàn tất khi ngắt phiên. CPU chưa hỗ trợ resume tương đương. Notebook tổng hợp chỉ đọc kết quả, không chạy lại training.

## 5. Đợt CPU — năm thực nghiệm một epoch

### 5.1. Thiết kế và kết quả

Các lượt dùng seed 42, ảnh 224 × 224, cùng split; mỗi lượt hoàn thành một epoch. Thời gian gồm train và validation theo pipeline.

| Run | Model | Strategy | LR | Batch | Val loss | Val accuracy | Thời gian (s) |
|---|---|---|---:|---:|---:|---:|---:|
| E1 | VGG16 | classifier-only | 0,001 | 32 | 0,524489 | 82,88% | 21.929,01 |
| E2 | DenseNet121 | classifier-only | 0,001 | 32 | 0,346216 | 87,84% | 5.407,23 |
| E3 | DenseNet121 | classifier-only | 0,0001 | 32 | 0,577797 | 83,44% | 5.329,62 |
| E4 | DenseNet121 | classifier-only | 0,001 | 64 | 0,367412 | 87,16% | 5.499,97 |
| E5_cpu_1epoch | DenseNet121 | fine-tune cuối | 0,0001 | 32 | 0,232135 | 92,10% | 6.135,23 |

Nguồn: `outputs/experiment_summary.csv`. `E5_finetuning` CPU dự kiến 10 epoch chỉ có minh chứng epoch 1, chưa hoàn tất; không tính thêm thành một thực nghiệm. M1/M2 là kế hoạch cũ chưa chạy, cũng không đưa vào kết quả.

### 5.2. Giải thích từng phép so sánh

**E1–E2, kiến trúc:** DenseNet121 cao hơn VGG16 4,96 điểm phần trăm validation accuracy. Đây là so sánh hai cấu hình classifier-only thực tế; VGG16 huấn luyện classifier lớn hơn nhiều nên không tách riêng được mọi tác động của kiến trúc và số tham số.

**E2–E3, learning rate:** LR 0,001 cao hơn LR 0,0001 là 4,40 điểm phần trăm sau một epoch. LR nhỏ có thể cần nhiều bước để đạt mức tối ưu tốt hơn; thực nghiệm hiện tại chưa chứng minh LR 0,001 luôn tốt hơn khi train dài.

**E2–E4, batch size:** batch 32 cao hơn batch 64 là 0,68 điểm phần trăm. Batch 64 không nhanh hơn trong hai lượt đo này. Với 45.000 ảnh, batch 32 có 1.407 bước/epoch, batch 64 có 704 bước; cùng epoch không có cùng số lần cập nhật optimizer.

**E3–E5, fine-tuning:** cùng LR 0,0001 và batch 32, mở block cuối tăng validation accuracy 8,66 điểm phần trăm so với classifier-only. Kết quả cho thấy lợi ích của cập nhật thêm feature extractor trong thiết lập đã chạy, chưa đo độ ổn định qua nhiều seed.

E5 được chọn trong đợt CPU và đạt test accuracy **91,81%**, test loss **0,245938**, weighted precision **0,918185**, recall **0,918100**, F1 **0,917776**. Chỉ E5 có test chính thức trong nhóm CPU.

## 6. Đợt Colab — hai model, mỗi model 10 epoch

Hai model chạy mới từ pretrained ImageNet trên Tesla T4, không nối tiếp checkpoint CPU. Thiết lập chung: LR 0,0001, batch 32, seed 42, Adam và weight decay 0,0001; fine-tune block cuối cùng classifier. VGG16 và DenseNet121 có số tham số học khác nhau như bảng ở mục 3.

### 6.1. Kết quả đầy đủ theo epoch

Các giá trị accuracy trong hai bảng dưới tính theo phần trăm.

#### vgg16

| Epoch | Train loss | Train accuracy (%) | Val loss | Val accuracy (%) |
|---:|---:|---:|---:|---:|
| 1 | 0.460515 | 84.42 | 0.290580 | 90.10 |
| 2 | 0.258787 | 91.21 | 0.290112 | 90.16 |
| 3 | 0.186853 | 93.66 | 0.279452 | 91.06 |
| 4 | 0.149282 | 95.09 | 0.281466 | 91.42 |
| 5 | 0.120066 | 95.96 | 0.289126 | 91.74 |
| 6 | 0.102988 | 96.60 | 0.308787 | 91.24 |
| 7 | 0.089317 | 97.08 | 0.292726 | 92.22 |
| 8 | 0.079530 | 97.40 | 0.334948 | 92.00 |
| 9 | 0.070564 | 97.70 | 0.334160 | 92.06 |
| 10 | 0.067992 | 97.78 | 0.373048 | 90.72 |

#### densenet121

| Epoch | Train loss | Train accuracy (%) | Val loss | Val accuracy (%) |
|---:|---:|---:|---:|---:|
| 1 | 0.390191 | 88.03 | 0.234431 | 91.98 |
| 2 | 0.207019 | 93.16 | 0.190190 | 93.20 |
| 3 | 0.150019 | 95.00 | 0.190007 | 93.30 |
| 4 | 0.112722 | 96.34 | 0.175117 | 94.16 |
| 5 | 0.087733 | 97.06 | 0.186220 | 94.00 |
| 6 | 0.067567 | 97.76 | 0.192501 | 93.66 |
| 7 | 0.053968 | 98.20 | 0.189708 | 94.06 |
| 8 | 0.048304 | 98.46 | 0.209055 | 93.58 |
| 9 | 0.040504 | 98.71 | 0.214262 | 93.52 |
| 10 | 0.036135 | 98.85 | 0.203657 | 94.00 |

### 6.2. Chọn model theo validation

| Model | Epoch được chọn | Val accuracy | Val loss |
|---|---:|---:|---:|
| VGG16 | 7 | 92,22% | 0,292726 |
| **DenseNet121** | **4** | **94,16%** | **0,175117** |

DenseNet121 cao hơn VGG16 **1,94 điểm phần trăm** ở checkpoint tốt nhất theo validation. Nhóm chọn DenseNet121 epoch 4 để đánh giá test. VGG16 có val loss nhỏ nhất ở epoch 3 nhưng accuracy cao nhất ở epoch 7; chọn epoch 7 là đúng quy tắc ưu tiên accuracy đã đặt ra.

## 7. Monitoring và giải thích TensorBoard

### 7.1. Ý nghĩa các tag

| Tag | Nội dung | Cách đọc kết quả của bài |
|---|---|---|
| `Loss/train` | CrossEntropy trên train | Giảm cho thấy mô hình tối ưu tốt hơn trên dữ liệu học |
| `Loss/val` | CrossEntropy trên validation | Theo dõi khả năng tổng quát hóa và mức phạt dự đoán sai |
| `Accuracy/train` | Tỷ lệ đúng khi train | Đọc cùng loss và validation |
| `Accuracy/val` | Tỷ lệ đúng trên validation | Tiêu chí chính để chọn checkpoint |
| `Gap/accuracy_pp` | 100 × (train accuracy − val accuracy) | Khoảng cách tính theo điểm phần trăm |
| `Gap/loss` | Val loss − train loss | Đọc theo xu hướng qua nhiều epoch |
| `Test/*` | Kết quả checkpoint đã lựa chọn | Một lần đánh giá, không phải đường học |

CPU E1–E5 mỗi lượt chỉ có **một điểm tại step 1** cho mỗi scalar epoch. Những điểm này đối chiếu cấu hình sau một epoch, không đủ phân tích xu hướng hội tụ. Colab có **10 điểm/model** cho train/validation, đủ để quan sát xu hướng trong khoảng đã chạy.

### 7.2. Đường học Colab

![Train/validation loss và accuracy qua 10 epoch](figures/colab_learning_curves.png)

**VGG16:** train loss giảm từ 0,460515 xuống 0,067992, train accuracy tăng từ 84,42% lên 97,78%. Val loss giảm đến 0,279452 ở epoch 3 nhưng tăng lên 0,373048 ở epoch 10. Val accuracy cao nhất 92,22% ở epoch 7, sau đó giảm còn 90,72%. Mô hình tiếp tục cải thiện trên train nhưng không cải thiện tương ứng trên validation: đây là dấu hiệu overfitting. Ở epoch 10, accuracy gap khoảng **7,06 điểm phần trăm**.

**DenseNet121:** train loss giảm từ 0,390191 xuống 0,036135; train accuracy tăng từ 88,03% lên 98,85%. Val loss thấp nhất **0,175117** và val accuracy cao nhất **94,16%** đều ở epoch 4. Các epoch sau có train loss thấp hơn nhưng val loss cao hơn; val accuracy dao động 93,52–94,06%. Đây cũng là dấu hiệu overfitting sau vùng checkpoint tốt nhất. Epoch 10 accuracy gap khoảng **4,85 điểm phần trăm**.

Không kết luận chỉ từ một giá trị gap: train có augmentation/dropout và chỉ số được tích lũy trong lúc weights thay đổi; validation đo sau epoch với model.eval(). Xu hướng loss nhiều epoch là minh chứng chính trong nhận xét trên. Kết quả chưa đánh giá biến thiên qua nhiều seed.

### 7.3. Vì sao test chỉ có một chấm?

Test Colab được đo **một lần** cho DenseNet121 checkpoint epoch 4, nên mỗi tag test có **một điểm tại step 4**. Train/validation đo mỗi epoch nên có đường 10 điểm. Không cần đo test mỗi epoch để tạo đường; việc chọn epoch dựa trên validation. Màu điểm là màu hiển thị của run, không phản ánh chất lượng kết quả.

### 7.4. Code ghi TensorBoard và nguồn log

```python
writer.add_scalar('Loss/train', train_loss, epoch)
writer.add_scalar('Loss/val', val_loss, epoch)
writer.add_scalar('Accuracy/train', train_accuracy, epoch)
writer.add_scalar('Accuracy/val', val_accuracy, epoch)
writer.flush()
```

TensorBoard hiện tại được tạo bởi `src/export_lab2_tensorboard.py` từ history thật, chia nhóm `CPU_1epoch` và `Colab_10epochs`; không nối các đợt thành cùng learning curve. Có thêm gap, kết quả test Colab và ảnh confusion matrix. Đây là bản tái xuất số đo lịch sử, không phải training live hoặc event logs Colab gốc. Các con số tái xuất không tạo thêm kết quả thực nghiệm mới.

```powershell
.\.venv\Scripts\python.exe src/export_lab2_tensorboard.py
.\.venv\Scripts\python.exe -m tensorboard.main --logdir outputs/tensorboard_current --port 6006
```

Mở localhost:6006, chọn một phiên export để tránh hiển thị trùng các phiên; smoothing = 0 để đọc điểm gốc. Bộ TensorBoard đang chạy tại localhost:6006 đã được kiểm tra qua API: 5 run CPU (mỗi scalar một điểm step 1), 2 run Colab (mỗi scalar train/validation 10 điểm) và 1 run Evaluation_densenet121 (mỗi metric test một điểm step 4). Các tag test thực tế là Test/loss, Test/accuracy, Test/precision_weighted, Test/recall_weighted và Test/f1_weighted. Biểu đồ dưới lấy trực tiếp scalar từ phiên đang phục vụ, không phải ảnh chụp giao diện. Snapshot kiểm tra lưu tại outputs/colab_10epochs/tensorboard_verified_snapshot.json.

![Dữ liệu xác minh trực tiếp từ TensorBoard hiện tại: Colab, CPU, gap và test](figures/tensorboard_current_verified.png)

## 8. Đánh giá đầu ra trên test

### 8.1. Quy trình code

Nạp `best.pth` của DenseNet121 epoch 4, dựng lại classifier 10 lớp và nạp state_dict. Dữ liệu test dùng eval transforms. Không cập nhật weights:

```python
model.load_state_dict(checkpoint['model'])
model.eval()
with torch.inference_mode():
    logits = model(images.to(device))
    predictions = logits.argmax(dim=1)
```

Logits dùng tính CrossEntropyLoss; nhãn argmax dùng tính accuracy/precision/recall/F1 và confusion matrix. Loss test cộng theo số mẫu rồi chia tổng 10.000 ảnh. Notebook Colab lưu predictions thật và metrics trên Drive; hiện workspace có bảng metrics đã làm tròn và ảnh output.

### 8.2. Kết quả DenseNet121 epoch 4

| Chỉ số | Giá trị |
|---|---:|
| Số ảnh test | 10.000 |
| Test loss | 0,191831 |
| Accuracy | **0,938700 = 93,87%** |
| Precision weighted | 0,939007 |
| Recall weighted | 0,938700 |
| F1 weighted | **0,938689** |

Accuracy tương ứng **9.387 ảnh đúng, 613 ảnh sai** theo giá trị accuracy đã lưu, không phải đếm lại predictions tại workspace. Validation 94,16% cao hơn test **0,29 điểm phần trăm**. Chênh lệch nhỏ trong lượt này không chứng minh độ ổn định qua nhiều seed.

Precision đánh giá độ chính xác của dự đoán theo lớp; recall đánh giá tỷ lệ tìm đúng mẫu thật theo lớp. Weighted metrics trung bình theo số mẫu thật của mỗi lớp. Với phân loại một nhãn, weighted recall bằng accuracy. Weighted F1 là trung bình F1 từng lớp, không tính bằng cách lấy harmonic mean của hai số weighted precision/recall đã tổng hợp. Loss đánh giá logits và mức phạt dự đoán sai, nên không thể thay bằng tỷ lệ sai.

### 8.3. Confusion matrix

![Confusion matrix DenseNet121, checkpoint epoch 4](../outputs/colab_10epochs/confusion_matrix.png)

Hàng biểu diễn nhãn thật, cột biểu diễn nhãn dự đoán. Ô đường chéo là ảnh phân loại đúng, ô ngoài đường chéo là nhầm lớp. Ảnh này trích từ output Colab đã chạy. Workspace chưa có `test_predictions.csv` gốc để tính lại support, metric từng lớp hoặc xếp hạng chính xác các cặp nhầm; báo cáo không tự dựng các số liệu đó từ accuracy tổng.

### 8.4. Phạm vi sử dụng test

Đợt CPU đã đánh giá E5 trước khi thực hiện đợt Colab. Vì vậy kết quả Colab là đánh giá bổ sung trên test đã được quan sát ở cấp dự án, không phải holdout hoàn toàn chưa từng được xem. Trong từng đợt, cấu hình/checkpoint được lựa chọn bằng validation, không dùng test để chọn epoch.

## 9. Nguồn code, artifact và khả năng kiểm tra

| Nội dung | Nơi kiểm tra |
|---|---|
| Split/transforms/DataLoader | `src/data.py` |
| Pretrained/classifier/freeze | `src/models.py` |
| Training CPU/checkpoint/logging | `src/train.py`, `main.py`, `configs/` |
| Tổng hợp CPU | `src/experiments.py`, `outputs/experiment_summary.csv` |
| Train Colab, resume, monitoring và test | `notebooks/Lab2_Colab_10epochs.ipynb` |
| Quá trình và kết quả tổng hợp | `notebooks/00_lab2_presentation_flow.ipynb` |
| History Colab | `outputs/colab_10epochs/<model>/history.csv` |
| Summary/test Colab | `outputs/colab_10epochs/summary.csv`, `test_metrics.json` |
| Nguồn dữ liệu trích xuất | `outputs/colab_10epochs/provenance.json` |
| TensorBoard cập nhật | `src/export_lab2_tensorboard.py`, `outputs/tensorboard_current/` |

History Colab tại workspace trích từ stdout đã lưu trong notebook; test metrics lấy từ bảng output làm tròn 6 chữ số. Chưa tải JSON test độ chính xác gốc, predictions, checkpoint và event logs Colab gốc từ Drive. Báo cáo sử dụng đúng phạm vi dữ liệu đang có, không tuyên bố đã chạy lại test tại máy.

## 10. Kết luận

Nhóm hoàn thành flow pretrained → adaptation → dữ liệu → training → thực nghiệm → monitoring → chọn checkpoint → test. Đợt CPU đã khảo sát LR, batch và chiến lược học trong ngân sách một epoch. Đợt Colab đã tạo đường học 10 epoch cho hai model, cho thấy dấu hiệu overfitting và lợi ích của chọn best checkpoint thay vì epoch cuối.

**Kết quả cuối của đợt Colab: DenseNet121 epoch 4 đạt 94,16% validation accuracy và 93,87% test accuracy, weighted F1 0,938689.** VGG16 đạt validation tốt nhất 92,22% ở epoch 7; chưa có test riêng cho VGG16 trong đợt này.

Giới hạn chính là một seed, ngân sách CPU/Colab khác nhau và chưa có predictions gốc tại workspace để phân tích lỗi từng lớp. Phần thực nghiệm cốt lõi đã hoàn thành; bước bàn giao còn lại là bổ sung artifact Colab gốc, không tính các lượt CPU dở hoặc kế hoạch chưa chạy thành kết quả.
