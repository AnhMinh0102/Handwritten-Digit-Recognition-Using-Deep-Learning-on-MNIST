"""Tải, tiền xử lý bộ dữ liệu MNIST và khởi tạo DataLoader cho mô hình AI."""

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import (
    BATCH_SIZE,
    IMAGE_CHANNELS,
    MNIST_MEAN,
    MNIST_STD,
    NUM_WORKERS,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SPLIT_INDICES_PATH,
    VAL_RATIO,
)


def get_mnist_transforms(
    normalize: bool = True,
    augment: bool = False,
    shear: float = 0.0,
) -> transforms.Compose:
    """Tạo chuỗi biến đổi tiền xử lý cho ảnh MNIST.

    - Luôn chuyển về ảnh xám 1 kênh -> Tensor (1, 28, 28) -> Chuẩn hóa.
    - Nếu augment=True (chỉ dùng cho tập Training): bổ sung xoay/dịch/co giãn
      (và nghiêng nét shear nếu shear > 0) để tăng độ bền với chữ viết tay thực tế.
    """
    steps = [transforms.Grayscale(num_output_channels=IMAGE_CHANNELS)]
    if augment:
        shear_arg = shear if shear > 0 else None
        steps.append(
            transforms.RandomAffine(
                degrees=12,
                translate=(0.08, 0.08),
                scale=(0.92, 1.08),
                shear=shear_arg,
            )
        )
    steps.append(transforms.ToTensor())
    if normalize:
        steps.append(transforms.Normalize(mean=MNIST_MEAN, std=MNIST_STD))
    return transforms.Compose(steps)


def load_raw_mnist(
    raw_dir: Path = RAW_DATA_DIR,
    download: bool = True,
) -> Tuple[datasets.MNIST, datasets.MNIST]:
    """Tải và trả về tập MNIST gốc (PIL Image) chưa biến đổi."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = datasets.MNIST(root=raw_dir, train=True, download=download)
    test_dataset = datasets.MNIST(root=raw_dir, train=False, download=download)
    return train_dataset, test_dataset


def _get_or_create_split_indices(
    targets: np.ndarray,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
    split_indices_path: Path = SPLIT_INDICES_PATH,
) -> Tuple[np.ndarray, np.ndarray]:
    """Đọc chỉ số chia Train/Val đã lưu (nếu khớp kích thước), hoặc tạo mới có phân tầng."""
    split_indices_path = Path(split_indices_path)
    expected_val_size = int(round(len(targets) * val_ratio))

    if split_indices_path.exists():
        data = np.load(split_indices_path)
        train_indices = data["train_indices"]
        val_indices = data["val_indices"]
        if (
            len(train_indices) + len(val_indices) == len(targets)
            and abs(len(val_indices) - expected_val_size) <= 1
        ):
            return train_indices, val_indices

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=val_ratio,
        random_state=seed,
    )
    train_indices, val_indices = next(splitter.split(np.zeros(len(targets)), targets))
    split_indices_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        split_indices_path,
        train_indices=train_indices.astype(np.int64),
        val_indices=val_indices.astype(np.int64),
    )
    return train_indices, val_indices


def get_mnist_datasets(
    raw_dir: Path = RAW_DATA_DIR,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
    normalize: bool = True,
    augment_train: bool = False,
    aug_shear: float = 0.0,
    download: bool = True,
) -> Tuple[Subset, Subset, datasets.MNIST]:
    """Chia tập huấn luyện MNIST (60.000 ảnh) thành Train và Validation có phân tầng.

    - Nếu augment_train=True, CHỈ tập Training được áp dụng Data Augmentation.
    - Tập Validation và Test luôn dùng transform chuẩn không biến đổi ngẫu nhiên.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio phải nằm trong khoảng (0, 1), nhận được: {val_ratio}")

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    eval_transform = get_mnist_transforms(normalize=normalize, augment=False)
    train_transform = (
        get_mnist_transforms(normalize=normalize, augment=True, shear=aug_shear)
        if augment_train
        else eval_transform
    )

    train_base_dataset = datasets.MNIST(
        root=raw_dir,
        train=True,
        transform=train_transform,
        download=download,
    )
    val_base_dataset = datasets.MNIST(
        root=raw_dir,
        train=True,
        transform=eval_transform,
        download=False,
    )
    test_dataset = datasets.MNIST(
        root=raw_dir,
        train=False,
        transform=eval_transform,
        download=download,
    )

    targets = np.asarray(val_base_dataset.targets)
    train_indices, val_indices = _get_or_create_split_indices(
        targets=targets,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_subset = Subset(train_base_dataset, train_indices.tolist())
    val_subset = Subset(val_base_dataset, val_indices.tolist())
    return train_subset, val_subset, test_dataset


def get_dataloaders(
    batch_size: int = BATCH_SIZE,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
    num_workers: int = NUM_WORKERS,
    raw_dir: Path = RAW_DATA_DIR,
    normalize: bool = True,
    augment_train: bool = False,
    aug_shear: float = 0.0,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Khởi tạo và trả về (train_loader, val_loader, test_loader)."""
    train_subset, val_subset, test_dataset = get_mnist_datasets(
        raw_dir=raw_dir,
        val_ratio=val_ratio,
        seed=seed,
        normalize=normalize,
        augment_train=augment_train,
        aug_shear=aug_shear,
        download=download,
    )

    use_pin_memory = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()
    print(f"Số mẫu Training  : {len(train_loader.dataset)} ({len(train_loader)} batches)")
    print(f"Số mẫu Validation: {len(val_loader.dataset)} ({len(val_loader)} batches)")
    print(f"Số mẫu Test      : {len(test_loader.dataset)} ({len(test_loader)} batches)")

    images, labels = next(iter(train_loader))
    print(
        f"Kích thước 1 batch ảnh: {tuple(images.shape)}, "
        f"dtype={images.dtype}, min={images.min():.4f}, max={images.max():.4f}, "
        f"mean={images.mean():.4f}, std={images.std():.4f}"
    )
    print(f"Kích thước 1 batch nhãn: {tuple(labels.shape)}, dtype={labels.dtype}")
