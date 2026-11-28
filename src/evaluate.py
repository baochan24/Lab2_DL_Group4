"""TV4 — đánh giá mô hình đã được chọn trên tập test."""

from typing import Any

import torch
from torch import nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def evaluate_model(
    model,
    test_loader,
    config: dict[str, Any],
) -> dict[str, float]:
    """Đánh giá mô hình trên test và trả về các metrics thực đo."""

    device_name = config.get("device") or "auto"

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device_name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Yêu cầu CUDA nhưng máy không có CUDA khả dụng.")

    model = model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    sample_images = None
    sample_labels = None
    sample_predictions = None
    total_loss = 0.0
    total_samples = 0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device).long()

            logits = model(images)

            if logits.ndim != 2 or logits.shape != (labels.size(0), 10):
                raise ValueError(
                    "CIFAR-10 yêu cầu logits có shape [B, 10], "
                    f"nhận được {tuple(logits.shape)}."
                )

            if not torch.isfinite(logits).all().item():
                raise ValueError("Logits chứa NaN hoặc Inf.")

            loss = criterion(logits, labels)

            if not torch.isfinite(loss).item():
                raise ValueError("Evaluation loss chứa NaN hoặc Inf.")

            predictions = logits.argmax(dim=1)

            if sample_images is None and config.get('evaluation_tensorboard_dir'):
                sample_images = images[:8].detach().cpu()
                sample_labels = labels[:8].cpu().tolist()
                sample_predictions = predictions[:8].cpu().tolist()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    if total_samples == 0:
        raise ValueError("Tập test không có dữ liệu.")

    metrics = {
        "test_loss": float(total_loss / total_samples),
        "accuracy": float(accuracy_score(all_labels, all_predictions)),
        "precision": float(precision_score(
            all_labels, all_predictions,
            average="weighted", zero_division=0,
        )),
        "recall": float(recall_score(
            all_labels, all_predictions,
            average="weighted", zero_division=0,
        )),
        "f1_score": float(f1_score(
            all_labels, all_predictions,
            average="weighted", zero_division=0,
        )),
    }

    if config.get("evaluation_tensorboard_dir"):
        from torch.utils.tensorboard import SummaryWriter
        from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
        import matplotlib.pyplot as plt
        classes = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
        ids = list(range(10))
        cm = confusion_matrix(all_labels, all_predictions, labels=ids)
        p, r, f, support = precision_recall_fscore_support(all_labels, all_predictions, labels=ids, zero_division=0)
        with SummaryWriter(str(config["evaluation_tensorboard_dir"])) as writer:
            for key, value in metrics.items():
                writer.add_scalar("Test/" + key, value, 0)
            for i, name in enumerate(classes):
                for key, value in [("precision",p[i]),("recall",r[i]),("f1",f[i])]:
                    writer.add_scalar("PerClass/" + name + "/" + key, value, 0)
            fig, ax = plt.subplots(figsize=(9,8))
            im = ax.imshow(cm, cmap="Blues")
            fig.colorbar(im, ax=ax)
            ax.set(xticks=ids, yticks=ids, xticklabels=classes, yticklabels=classes, xlabel="Predicted", ylabel="Actual")
            ax.tick_params(axis="x", rotation=45)
            for i in ids:
                for j in ids:
                    ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
            fig.tight_layout()
            writer.add_figure("Evaluation/confusion_matrix", fig, 0)
            if sample_images is not None:
                mean = torch.tensor([.485,.456,.406]).view(1,3,1,1)
                std = torch.tensor([.229,.224,.225]).view(1,3,1,1)
                images = (sample_images * std + mean).clamp(0,1)
                for i, image in enumerate(images):
                    writer.add_image(f"Predictions/{i}_true_{classes[sample_labels[i]]}_pred_{classes[sample_predictions[i]]}", image, 0)
            if config.get("monitor_graph", False) and sample_images is not None:
                try:
                    writer.add_graph(model, sample_images[:1].to(device))
                except Exception as error:
                    print(f"Optional graph unavailable: {error}")
    return metrics
