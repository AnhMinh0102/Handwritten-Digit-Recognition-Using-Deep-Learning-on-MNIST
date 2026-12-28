"""Đánh giá chi tiết và so sánh 3 mô hình trên tập Test (10.000 ảnh) bằng Scikit-learn & Matplotlib."""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    CHECKPOINTS_DIR,
    EVALUATION_SUMMARY_CSV,
    EVALUATION_SUMMARY_JSON,
    FIGURES_DIR,
    LOGS_DIR,
    MNIST_MEAN,
    MNIST_STD,
    MODEL_ORDER,
    NUM_CLASSES,
    TRAINING_SUMMARY_JSON,
)
from src.dataset import get_dataloaders
from src.model import MODEL_DISPLAY_NAMES, build_model, count_parameters


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> Tuple[nn.Module, Dict]:
    """Nạp kiến trúc và trọng số mô hình từ tệp checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = checkpoint["model_name"]
    model = build_model(model_name, num_classes=checkpoint.get("num_classes", NUM_CLASSES))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict_on_loader(
    model: nn.Module,
    loader,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Trả về (test_loss, y_true, y_pred, probs) trên toàn bộ DataLoader."""
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    total = 0
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        total += batch_size

        all_targets.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        running_loss / total,
        np.concatenate(all_targets),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


MODEL_COLORS = {
    "mlp": "#E45756",
    "baseline_cnn": "#4C78A8",
    "improved_cnn": "#54A24B",
    "resnet_gap": "#F58518",
}


def plot_training_curves(available_models: List[str], fig_path: Path) -> None:
    """Vẽ biểu đồ 2x2 so sánh Train/Val Loss & Accuracy của các mô hình."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    metrics = [
        ("train_loss", "Training Loss", "Loss", axes[0, 0]),
        ("val_loss", "Validation Loss", "Loss", axes[0, 1]),
        ("train_acc", "Training Accuracy (%)", "Accuracy (%)", axes[1, 0]),
        ("val_acc", "Validation Accuracy (%)", "Accuracy (%)", axes[1, 1]),
    ]

    for model_name in available_models:
        hist_path = LOGS_DIR / f"{model_name}_history.csv"
        if not hist_path.exists():
            continue
        df = pd.read_csv(hist_path)
        label = MODEL_DISPLAY_NAMES[model_name]
        color = MODEL_COLORS.get(model_name, None)

        for col, title, ylabel, ax in metrics:
            y = df[col] * 100.0 if col.endswith("_acc") else df[col]
            ax.plot(df["epoch"], y, marker="o", markersize=4, linewidth=2, label=label, color=color)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend()

    fig.suptitle(
        f"So sánh quá trình huấn luyện giữa {len(available_models)} mô hình trên MNIST",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def plot_single_confusion_matrix(
    cm: np.ndarray,
    title: str,
    fig_path: Path,
) -> None:
    """Vẽ và lưu Confusion Matrix 10x10 rõ nét cho một mô hình."""
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(NUM_CLASSES)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title(title)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices_side_by_side(
    cms: Dict[str, np.ndarray],
    accuracies: Dict[str, float],
    fig_path: Path,
) -> None:
    """Vẽ các Confusion Matrix cạnh nhau (hoặc lưới 2x2 nếu có 4 mô hình)."""
    n = len(cms)
    if n == 4:
        rows, cols = 2, 2
        fig, axes = plt.subplots(rows, cols, figsize=(11.5, 10.2))
        flat_axes = axes.ravel()
    else:
        fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.8))
        flat_axes = [axes] if n == 1 else list(axes)

    ticks = np.arange(NUM_CLASSES)
    for ax, (model_name, cm) in zip(flat_axes, cms.items()):
        ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(
            f"{MODEL_DISPLAY_NAMES[model_name]}\nTest Acc: {accuracies[model_name] * 100:.2f}%"
        )
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}",
                    ha="center",
                    va="center",
                    fontsize=7.5 if n == 4 else 7,
                    color="white" if cm[i, j] > thresh else "black",
                )

    fig.suptitle("So sánh Confusion Matrix trên tập Test (10.000 ảnh)", fontsize=13.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def plot_model_comparison_bar(df: pd.DataFrame, fig_path: Path) -> None:
    """Biểu đồ cột so sánh Accuracy, Số tham số và Số lỗi trên tập Test."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    labels = df["display_name"].tolist()
    model_names = df["model_name"].tolist()
    colors = [MODEL_COLORS.get(m, "#4C78A8") for m in model_names]
    x = np.arange(len(labels))

    # 1. Test Accuracy
    test_acc_pct = df["test_acc"] * 100.0
    bars = axes[0].bar(x, test_acc_pct, color=colors, width=0.58)
    ymin = max(90.0, float(test_acc_pct.min()) - 1.0)
    axes[0].set_ylim(ymin, 100.35)
    axes[0].set_title("Độ chính xác tập Test (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, test_acc_pct):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.08,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # 2. Số tham số (nghìn)
    params_k = df["num_params"] / 1000.0
    bars = axes[1].bar(x, params_k, color=colors, width=0.58)
    axes[1].set_ylim(0, float(params_k.max()) * 1.22)
    axes[1].set_title("Số lượng tham số (nghìn)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, df["num_params"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + float(params_k.max()) * 0.025,
            f"{int(val):,}",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )

    # 3. Số mẫu dự đoán sai trên 10.000 ảnh Test
    errors = df["num_errors"].tolist()
    bars = axes[2].bar(x, errors, color=colors, width=0.58)
    axes[2].set_ylim(0, max(errors) * 1.25)
    axes[2].set_title("Số ảnh đoán sai / 10.000 ảnh Test")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=15, ha="right")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, errors):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(errors) * 0.03,
            f"{int(val)}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(f"Tổng quan so sánh hiệu năng {len(labels)} mô hình trên MNIST", fontsize=13.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def plot_per_class_f1(per_class_f1: Dict[str, np.ndarray], fig_path: Path) -> None:
    """So sánh F1-score từng chữ số (0-9) giữa các mô hình."""
    x = np.arange(NUM_CLASSES)
    n = len(per_class_f1)
    width = min(0.26, 0.80 / max(1, n))

    fig, ax = plt.subplots(figsize=(12, 5.0))
    offsets = np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * width
    all_vals = []
    for offset, (model_name, f1_scores) in zip(offsets, per_class_f1.items()):
        vals = f1_scores * 100.0
        all_vals.extend(vals.tolist())
        ax.bar(
            x + offset,
            vals,
            width=width,
            label=MODEL_DISPLAY_NAMES[model_name],
            color=MODEL_COLORS.get(model_name, None),
        )

    ymin = max(90.0, min(all_vals) - 1.0)
    ax.set_ylim(ymin, 101.0)
    ax.set_xticks(x)
    ax.set_xlabel("Chữ số (Nhãn)")
    ax.set_ylabel("F1-score (%)")
    ax.set_title("So sánh F1-score từng chữ số (0–9) trên tập Test")
    ax.legend(ncol=n, loc="upper center", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def plot_misclassified_samples(
    test_dataset,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    model_display_name: str,
    fig_path: Path,
    max_samples: int = 20,
) -> None:
    """Trực quan hóa tối đa 20 ảnh bị dự đoán sai của mô hình tốt nhất."""
    wrong_indices = np.where(y_true != y_pred)[0]
    if len(wrong_indices) == 0:
        return

    # Ưu tiên hiển thị các ca mô hình tự tin sai nhất trước (dễ phân tích báo cáo)
    wrong_conf = probs[wrong_indices, y_pred[wrong_indices]]
    order = np.argsort(-wrong_conf)[:max_samples]
    selected = wrong_indices[order]

    cols = 5
    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.3))
    axes = np.atleast_2d(axes)

    mean, std = MNIST_MEAN[0], MNIST_STD[0]
    for ax in axes.ravel():
        ax.axis("off")

    for ax, idx in zip(axes.ravel(), selected):
        img_tensor, _ = test_dataset[int(idx)]
        img = img_tensor.squeeze(0).numpy() * std + mean
        img = np.clip(img, 0.0, 1.0)
        true_lbl = int(y_true[idx])
        pred_lbl = int(y_pred[idx])
        conf = float(probs[idx, pred_lbl]) * 100.0

        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"Thật: {true_lbl} | Đoán: {pred_lbl}\n({conf:.1f}%)",
            fontsize=9.5,
            color="#C43E3D",
        )
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Một số mẫu dự đoán sai của {model_display_name} (tổng {len(wrong_indices)}/10.000 ảnh)",
        fontsize=12.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def get_top_confusions(cm: np.ndarray, top_k: int = 5) -> str:
    """Trả về chuỗi các cặp nhãn (thực tế -> dự đoán) bị nhầm nhiều nhất."""
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), i, j))
    pairs.sort(reverse=True)
    return "; ".join(f"{t}->{p} ({c})" for c, t, p in pairs[:top_k])


def run_evaluation() -> None:
    device = get_device()
    print(f"Đánh giá trên thiết bị: {device}")

    _, _, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE,
        augment_train=False,
        download=False,
    )
    test_dataset = test_loader.dataset

    train_meta_map: Dict[str, Dict] = {}
    if TRAINING_SUMMARY_JSON.exists():
        for row in json.loads(TRAINING_SUMMARY_JSON.read_text(encoding="utf-8")):
            train_meta_map[row["model_name"]] = row

    available_models = [
        name for name in MODEL_ORDER if (CHECKPOINTS_DIR / f"{name}_best.pth").exists()
    ]
    if not available_models:
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint nào trong {CHECKPOINTS_DIR}. Hãy chạy `python -m src.train` trước."
        )

    eval_rows: List[Dict] = []
    cms: Dict[str, np.ndarray] = {}
    accuracies: Dict[str, float] = {}
    per_class_f1_map: Dict[str, np.ndarray] = {}
    preds_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for model_name in available_models:
        ckpt_path = CHECKPOINTS_DIR / f"{model_name}_best.pth"
        model, ckpt = load_checkpoint_model(ckpt_path, device)
        test_loss, y_true, y_pred, probs = predict_on_loader(model, test_loader, device)

        acc = accuracy_score(y_true, y_pred)
        precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        _, _, f1_per_class, _ = precision_recall_fscore_support(
            y_true, y_pred, average=None, labels=list(range(NUM_CLASSES)), zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
        num_errors = int((y_true != y_pred).sum())

        # Lưu classification report từng mô hình
        report_dict = classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            output_dict=True,
            zero_division=0,
        )
        report_df = pd.DataFrame(report_dict).transpose()
        report_path = LOGS_DIR / f"{model_name}_classification_report.csv"
        report_df.to_csv(report_path, encoding="utf-8")

        # Lưu Confusion Matrix riêng từng mô hình
        cm_path = FIGURES_DIR / f"confusion_matrix_{model_name}.png"
        plot_single_confusion_matrix(
            cm,
            title=(
                f"Confusion Matrix — {MODEL_DISPLAY_NAMES[model_name]} "
                f"(Test Acc: {acc * 100:.2f}%, Sai: {num_errors}/10.000)"
            ),
            fig_path=cm_path,
        )

        cms[model_name] = cm
        accuracies[model_name] = acc
        per_class_f1_map[model_name] = f1_per_class
        preds_cache[model_name] = (y_true, y_pred, probs)

        train_meta = train_meta_map.get(model_name, {})
        eval_rows.append(
            {
                "model_name": model_name,
                "display_name": MODEL_DISPLAY_NAMES[model_name],
                "num_params": count_parameters(model),
                "epochs": ckpt.get("epochs", train_meta.get("epochs")),
                "use_augmentation": ckpt.get("use_augmentation", False),
                "best_epoch": ckpt.get("best_epoch"),
                "best_val_acc": round(float(ckpt.get("best_val_acc", 0.0)), 6),
                "test_loss": round(float(test_loss), 6),
                "test_acc": round(float(acc), 6),
                "macro_precision": round(float(precision_m), 6),
                "macro_recall": round(float(recall_m), 6),
                "macro_f1": round(float(f1_m), 6),
                "num_errors": num_errors,
                "total_time_sec": train_meta.get("total_time_sec"),
                "top_confusions": get_top_confusions(cm, top_k=5),
                "checkpoint_path": str(ckpt_path),
            }
        )

    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_csv(EVALUATION_SUMMARY_CSV, index=False, encoding="utf-8")
    EVALUATION_SUMMARY_JSON.write_text(
        json.dumps(eval_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Chọn mô hình tốt nhất theo test_acc (tie-break theo test_loss)
    best_row = max(eval_rows, key=lambda r: (r["test_acc"], -r["test_loss"]))
    best_model_name = best_row["model_name"]
    shutil.copy2(best_row["checkpoint_path"], BEST_MODEL_PATH)

    # Xuất các biểu đồ so sánh phục vụ báo cáo
    plot_training_curves(available_models, FIGURES_DIR / "training_curves_comparison.png")
    plot_confusion_matrices_side_by_side(
        cms, accuracies, FIGURES_DIR / "confusion_matrices_comparison.png"
    )
    plot_model_comparison_bar(df_eval, FIGURES_DIR / "model_comparison_bar.png")
    plot_per_class_f1(per_class_f1_map, FIGURES_DIR / "per_class_f1_comparison.png")

    y_true_b, y_pred_b, probs_b = preds_cache[best_model_name]
    plot_misclassified_samples(
        test_dataset=test_dataset,
        y_true=y_true_b,
        y_pred=y_pred_b,
        probs=probs_b,
        model_display_name=MODEL_DISPLAY_NAMES[best_model_name],
        fig_path=FIGURES_DIR / f"misclassified_{best_model_name}.png",
        max_samples=20,
    )

    print("\n" + "=" * 78)
    print("BẢNG SO SÁNH KẾT QUẢ TRÊN TẬP TEST (10.000 ẢNH)")
    print("=" * 78)
    cols = [
        "display_name",
        "num_params",
        "best_val_acc",
        "test_loss",
        "test_acc",
        "macro_f1",
        "num_errors",
        "total_time_sec",
    ]
    print(df_eval[cols].to_string(index=False))
    print("\nCặp nhãn nhầm lẫn nhiều nhất:")
    for row in eval_rows:
        print(f"- {row['display_name']:<14}: {row['top_confusions']}")

    print(
        f"\n-> Mô hình tốt nhất được sao chép tới {BEST_MODEL_PATH}: "
        f"{best_row['display_name']} (test_acc={best_row['test_acc'] * 100:.2f}%)"
    )
    print(f"-> Bảng so sánh CSV  : {EVALUATION_SUMMARY_CSV}")
    print(f"-> Bảng so sánh JSON : {EVALUATION_SUMMARY_JSON}")
    print(f"-> Thư mục biểu đồ   : {FIGURES_DIR}")


if __name__ == "__main__":
    run_evaluation()
