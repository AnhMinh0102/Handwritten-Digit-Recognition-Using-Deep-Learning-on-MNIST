"""Khám phá, kiểm tra tiền xử lý và trực quan hóa bộ dữ liệu MNIST (Bước 2.1 & 2.2)."""

from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    BATCH_SIZE,
    FIGURES_DIR,
    LOGS_DIR,
    MNIST_MEAN,
    MNIST_STD,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    VAL_RATIO,
)
from src.dataset import (
    get_dataloaders,
    get_mnist_datasets,
    load_raw_mnist,
)


def _count_labels(labels: Iterable[int]) -> np.ndarray:
    return np.bincount(np.asarray(list(labels), dtype=np.int64), minlength=NUM_CLASSES)


def save_label_distribution(
    raw_train_labels: np.ndarray,
    train_split_labels: np.ndarray,
    val_split_labels: np.ndarray,
    test_labels: np.ndarray,
    csv_path: Path,
    fig_path: Path,
) -> pd.DataFrame:
    """Lưu bảng thống kê và biểu đồ phân bố nhãn 0-9."""
    df = pd.DataFrame(
        {
            "label": list(range(NUM_CLASSES)),
            "train_full_60k": _count_labels(raw_train_labels),
            "train_split": _count_labels(train_split_labels),
            "val_split": _count_labels(val_split_labels),
            "test_10k": _count_labels(test_labels),
        }
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    # Biểu đồ cột phân bố nhãn sau khi chia Train / Val / Test
    x = np.arange(NUM_CLASSES)
    width = 0.27

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, df["train_split"], width, label=f"Train ({len(train_split_labels):,})")
    ax.bar(x, df["val_split"], width, label=f"Validation ({len(val_split_labels):,})")
    ax.bar(x + width, df["test_10k"], width, label=f"Test ({len(test_labels):,})")

    ax.set_title("Phân bố nhãn bộ dữ liệu MNIST (0–9)")
    ax.set_xlabel("Chữ số (Nhãn)")
    ax.set_ylabel("Số lượng ảnh")
    ax.set_xticks(x)
    ax.set_ylim(0, df["train_split"].max() * 1.18)
    ax.legend(ncol=3, loc="upper center")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return df


def save_sample_grid(
    raw_train_dataset,
    fig_path: Path,
    samples_per_class: int = 5,
) -> None:
    """Trực quan hóa các ảnh chữ số đại diện từ 0 đến 9 (lưới 10 x samples_per_class)."""
    targets = np.asarray(raw_train_dataset.targets)
    fig, axes = plt.subplots(
        NUM_CLASSES,
        samples_per_class,
        figsize=(samples_per_class * 1.4, NUM_CLASSES * 1.2),
    )

    for digit in range(NUM_CLASSES):
        indices = np.where(targets == digit)[0][:samples_per_class]
        for col, idx in enumerate(indices):
            img, _ = raw_train_dataset[int(idx)]
            ax = axes[digit, col]
            ax.imshow(img, cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"Nhãn {digit}", fontsize=10, rotation=0, labelpad=32, va="center")

    fig.suptitle("Mẫu ảnh chữ số viết tay đại diện trong MNIST (0–9)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def save_preprocessing_comparison(
    raw_pixels: np.ndarray,
    normalized_pixels: np.ndarray,
    fig_path: Path,
) -> None:
    """Vẽ histogram so sánh phân bố giá trị pixel trước và sau chuẩn hóa."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].hist(raw_pixels, bins=50, color="#4C78A8", alpha=0.85)
    axes[0].set_title("Trước chuẩn hóa (Pixel gốc [0, 255])")
    axes[0].set_xlabel("Giá trị pixel")
    axes[0].set_ylabel("Tần suất")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].hist(normalized_pixels, bins=50, color="#F58518", alpha=0.85)
    axes[1].set_title(
        f"Sau chuẩn hóa (mean={MNIST_MEAN[0]}, std={MNIST_STD[0]})"
    )
    axes[1].set_xlabel("Giá trị pixel chuẩn hóa")
    axes[1].set_ylabel("Tần suất")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def run_exploration() -> None:
    """Thực hiện đầy đủ Bước 2.1 và kiểm chứng Bước 2.2."""
    print("=== BƯỚC 2.1: THU THẬP & KHÁM PHÁ DỮ LIỆU MNIST ===")
    raw_train, raw_test = load_raw_mnist(raw_dir=RAW_DATA_DIR, download=True)

    sample_img, sample_label = raw_train[0]
    print(f"Số lượng ảnh tập huấn luyện gốc : {len(raw_train):,}")
    print(f"Số lượng ảnh tập kiểm thử (Test): {len(raw_test):,}")
    print(f"Định dạng ảnh gốc               : mode={sample_img.mode}, size={sample_img.size}")
    print(f"Shape dữ liệu gốc (train)       : {tuple(raw_train.data.shape)}, dtype={raw_train.data.dtype}")
    print(f"Khoảng giá trị pixel gốc        : [{raw_train.data.min().item()}, {raw_train.data.max().item()}]")
    print(f"Ví dụ mẫu đầu tiên              : nhãn = {sample_label}")

    print("\n=== BƯỚC 2.2: TIỀN XỬ LÝ, CHIA TẬP & KIỂM TRA DATALOADER ===")
    train_subset, val_subset, test_dataset = get_mnist_datasets(
        raw_dir=RAW_DATA_DIR,
        val_ratio=VAL_RATIO,
        normalize=True,
        download=False,
    )
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE,
        val_ratio=VAL_RATIO,
        raw_dir=RAW_DATA_DIR,
        normalize=True,
        download=False,
    )

    full_targets = np.asarray(raw_train.targets)
    train_split_labels = full_targets[train_subset.indices]
    val_split_labels = full_targets[val_subset.indices]
    test_labels = np.asarray(test_dataset.targets)

    print(f"Tỷ lệ Validation                : {VAL_RATIO * 100:.0f}%")
    print(f"Số mẫu Training sau chia        : {len(train_subset):,} ({len(train_loader)} batches)")
    print(f"Số mẫu Validation sau chia      : {len(val_subset):,} ({len(val_loader)} batches)")
    print(f"Số mẫu Test giữ nguyên          : {len(test_dataset):,} ({len(test_loader)} batches)")

    batch_images, batch_labels = next(iter(train_loader))
    print(f"Shape tensor 1 ảnh              : {tuple(train_subset[0][0].shape)}")
    print(f"Shape batch đầu vào CNN         : {tuple(batch_images.shape)} (N, C, H, W)")
    print(f"Shape nhãn batch                : {tuple(batch_labels.shape)}, dtype={batch_labels.dtype}")
    print(
        f"Thống kê pixel sau chuẩn hóa    : "
        f"min={batch_images.min():.4f}, max={batch_images.max():.4f}, "
        f"mean={batch_images.mean():.4f}, std={batch_images.std():.4f}"
    )

    # Lưu bảng thống kê phân bố nhãn
    csv_path = LOGS_DIR / "mnist_label_distribution.csv"
    dist_fig_path = FIGURES_DIR / "mnist_label_distribution.png"
    df_dist = save_label_distribution(
        raw_train_labels=full_targets,
        train_split_labels=train_split_labels,
        val_split_labels=val_split_labels,
        test_labels=test_labels,
        csv_path=csv_path,
        fig_path=dist_fig_path,
    )
    print("\nPhân bố nhãn (0–9):")
    print(df_dist.to_string(index=False))

    # Trực quan hóa mẫu 0–9
    samples_fig_path = FIGURES_DIR / "mnist_samples_0_to_9.png"
    save_sample_grid(raw_train, fig_path=samples_fig_path, samples_per_class=5)

    # So sánh trước/sau chuẩn hóa trên cùng 64 ảnh đầu tiên của tập Training
    raw_batch = raw_train.data[train_subset.indices[:BATCH_SIZE]].numpy().ravel()
    norm_batch = np.concatenate([train_subset[i][0].numpy().ravel() for i in range(BATCH_SIZE)])
    prep_fig_path = FIGURES_DIR / "mnist_preprocessing_check.png"
    save_preprocessing_comparison(raw_batch, norm_batch, fig_path=prep_fig_path)

    # Lưu chỉ số chia Train/Val để tái lập chính xác ở các bước sau
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    split_indices_path = PROCESSED_DATA_DIR / "split_indices.npz"
    np.savez(
        split_indices_path,
        train_indices=np.asarray(train_subset.indices, dtype=np.int64),
        val_indices=np.asarray(val_subset.indices, dtype=np.int64),
    )

    print("\nĐã lưu các kết quả:")
    print(f"- Bảng phân bố nhãn   : {csv_path}")
    print(f"- Biểu đồ mẫu 0–9     : {samples_fig_path}")
    print(f"- Biểu đồ phân bố nhãn: {dist_fig_path}")
    print(f"- Biểu đồ chuẩn hóa   : {prep_fig_path}")
    print(f"- Chỉ số chia tập     : {split_indices_path}")


if __name__ == "__main__":
    run_exploration()
