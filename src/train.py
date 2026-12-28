"""Kịch bản huấn luyện và lưu kết quả cho 3 mô hình: MLP, Baseline CNN, Improved CNN.

Chạy toàn bộ 3 mô hình:
    python -m src.train

Chạy riêng một hoặc nhiều mô hình:
    python -m src.train --models improved_cnn
    python -m src.train --models baseline_cnn improved_cnn --epochs 15
"""

import argparse
import json
import random
import shutil
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    CHECKPOINTS_DIR,
    DEFAULT_TRAIN_CONFIGS,
    IMAGE_SIZE,
    LOGS_DIR,
    MNIST_MEAN,
    MNIST_STD,
    MODEL_ORDER,
    NUM_CLASSES,
    RANDOM_SEED,
    TRAINING_SUMMARY_CSV,
    TRAINING_SUMMARY_JSON,
    VAL_RATIO,
)
from src.dataset import get_dataloaders
from src.model import MODEL_DISPLAY_NAMES, build_model, count_parameters


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Cố định seed để đảm bảo khả năng tái lập kết quả thực nghiệm."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Ưu tiên sử dụng GPU CUDA nếu khả dụng."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Huấn luyện 1 epoch và trả về (loss trung bình, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Đánh giá mô hình trên một DataLoader (Validation hoặc Test)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


def train_model(
    model_name: str,
    device: torch.device,
    epochs_override: Optional[int] = None,
    batch_size: int = BATCH_SIZE,
    seed: int = RANDOM_SEED,
) -> Dict:
    """Huấn luyện một mô hình, lưu best checkpoint và lịch sử huấn luyện."""
    cfg = DEFAULT_TRAIN_CONFIGS[model_name]
    display_name = cfg["display_name"]
    epochs = epochs_override if epochs_override is not None else cfg["epochs"]
    use_aug = cfg["use_augmentation"]
    aug_shear = float(cfg.get("aug_shear", 0.0))
    label_smoothing = float(cfg.get("label_smoothing", 0.0))
    use_scheduler = cfg["use_scheduler"]

    set_seed(seed)
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=batch_size,
        val_ratio=VAL_RATIO,
        seed=seed,
        augment_train=use_aug,
        aug_shear=aug_shear,
        download=True,
    )

    model = build_model(model_name, num_classes=NUM_CLASSES).to(device)
    num_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    if cfg["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
        )
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
        )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-5,
        )
        if use_scheduler
        else None
    )

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINTS_DIR / f"{model_name}_best.pth"
    history_path = LOGS_DIR / f"{model_name}_history.csv"

    print("\n" + "=" * 72)
    print(
        f"HUẤN LUYỆN: {display_name} ({model_name}) | "
        f"params={num_params:,} | epochs={epochs} | aug={use_aug} "
        f"(shear={aug_shear}) | ls={label_smoothing} | device={device}"
    )
    print("=" * 72)

    history_rows: List[Dict] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate_loader(model, val_loader, criterion, device)

        if scheduler is not None:
            scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": current_lr,
                "epoch_time_sec": epoch_time,
            }
        )

        # Lưu checkpoint tốt nhất theo val_acc (nếu bằng nhau thì ưu tiên val_loss nhỏ hơn)
        is_best = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-12 and val_loss < best_val_loss
        )
        marker = ""
        if is_best:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_name": model_name,
                    "display_name": display_name,
                    "state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_acc": best_val_acc,
                    "num_params": num_params,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "optimizer": cfg["optimizer"],
                    "initial_lr": cfg["lr"],
                    "weight_decay": cfg["weight_decay"],
                    "use_augmentation": use_aug,
                    "aug_shear": aug_shear,
                    "label_smoothing": label_smoothing,
                    "use_scheduler": use_scheduler,
                    "seed": seed,
                    "num_classes": NUM_CLASSES,
                    "image_size": IMAGE_SIZE,
                    "mnist_mean": MNIST_MEAN,
                    "mnist_std": MNIST_STD,
                },
                checkpoint_path,
            )
            marker = " *"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} acc={train_acc * 100:6.2f}% | "
            f"val_loss={val_loss:.4f} acc={val_acc * 100:6.2f}% | "
            f"lr={current_lr:.2e} | {epoch_time:4.1f}s{marker}"
        )

    total_time = time.perf_counter() - total_start
    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(history_path, index=False, encoding="utf-8")

    summary = {
        "model_name": model_name,
        "display_name": display_name,
        "num_params": num_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": cfg["optimizer"],
        "initial_lr": cfg["lr"],
        "weight_decay": cfg["weight_decay"],
        "use_augmentation": use_aug,
        "aug_shear": aug_shear,
        "label_smoothing": label_smoothing,
        "use_scheduler": use_scheduler,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_acc": round(best_val_acc, 6),
        "final_train_loss": round(float(history_rows[-1]["train_loss"]), 6),
        "final_train_acc": round(float(history_rows[-1]["train_acc"]), 6),
        "total_time_sec": round(total_time, 2),
        "avg_epoch_time_sec": round(total_time / epochs, 2),
        "device": str(device),
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path),
    }

    print(
        f"-> Hoàn tất {display_name}: best_val_acc={best_val_acc * 100:.2f}% "
        f"(epoch {best_epoch}), val_loss={best_val_loss:.4f}, "
        f"thời gian={total_time:.1f}s"
    )
    print(f"-> Checkpoint: {checkpoint_path}")
    print(f"-> Lịch sử   : {history_path}")
    return summary


def save_training_summaries(summaries: List[Dict]) -> None:
    """Lưu (gộp) bảng tổng hợp kết quả huấn luyện và sao chép mô hình tốt nhất làm mặc định."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, Dict] = {}
    if TRAINING_SUMMARY_JSON.exists():
        for row in json.loads(TRAINING_SUMMARY_JSON.read_text(encoding="utf-8")):
            merged[row["model_name"]] = row
    for item in summaries:
        merged[item["model_name"]] = item

    ordered_summaries = [
        merged[name] for name in MODEL_ORDER if name in merged
    ] + [
        row for name, row in merged.items() if name not in MODEL_ORDER
    ]

    df = pd.DataFrame(ordered_summaries)
    df.to_csv(TRAINING_SUMMARY_CSV, index=False, encoding="utf-8")
    TRAINING_SUMMARY_JSON.write_text(
        json.dumps(ordered_summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    best_entry = max(
        ordered_summaries,
        key=lambda item: (item["best_val_acc"], -item["best_val_loss"]),
    )
    shutil.copy2(best_entry["checkpoint_path"], BEST_MODEL_PATH)

    print("\n" + "=" * 72)
    print("TỔNG KẾT HUẤN LUYỆN (THEO TẬP VALIDATION)")
    print("=" * 72)
    cols = [
        "display_name",
        "num_params",
        "epochs",
        "use_augmentation",
        "best_epoch",
        "best_val_loss",
        "best_val_acc",
        "total_time_sec",
    ]
    print(df[cols].to_string(index=False))
    print(f"\n-> Đã lưu bảng tổng hợp : {TRAINING_SUMMARY_CSV}")
    print(f"-> Đã lưu JSON tổng hợp : {TRAINING_SUMMARY_JSON}")
    print(
        f"-> Mô hình mặc định cho giao diện ({BEST_MODEL_PATH}): "
        f"{best_entry['display_name']} (val_acc={best_entry['best_val_acc'] * 100:.2f}%)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện 3 mô hình nhận diện chữ số MNIST (MLP, Baseline CNN, Improved CNN)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_ORDER),
        choices=list(MODEL_DISPLAY_NAMES.keys()),
        help="Danh sách mô hình cần huấn luyện.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Ghi đè số epoch cho tất cả mô hình được chọn.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Kích thước batch (mặc định: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (mặc định: {RANDOM_SEED}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Thiết bị huấn luyện: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    summaries: List[Dict] = []
    for model_name in args.models:
        summary = train_model(
            model_name=model_name,
            device=device,
            epochs_override=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        summaries.append(summary)

    save_training_summaries(summaries)


if __name__ == "__main__":
    main()
