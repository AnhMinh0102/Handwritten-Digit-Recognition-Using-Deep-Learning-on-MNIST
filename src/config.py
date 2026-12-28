"""Cấu hình đường dẫn và tham số dùng chung cho toàn dự án."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Thư mục dữ liệu
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Thư mục kết quả huấn luyện
OUTPUTS_DIR = BASE_DIR / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
FIGURES_DIR = OUTPUTS_DIR / "figures"
LOGS_DIR = OUTPUTS_DIR / "logs"

# Đường dẫn mặc định cho tệp trọng số mô hình tốt nhất
BEST_MODEL_PATH = CHECKPOINTS_DIR / "mnist_cnn_best.pth"

# Thông số bộ dữ liệu MNIST
IMAGE_CHANNELS = 1
IMAGE_SIZE = (28, 28)
NUM_CLASSES = 10
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

# Thông số chia tập dữ liệu và DataLoader
RANDOM_SEED = 42
VAL_RATIO = 0.1  # 10% của 60.000 -> 54.000 Train / 6.000 Val
BATCH_SIZE = 64
NUM_WORKERS = 0  # An toàn trên Windows khi chạy cục bộ

# Tệp lưu chỉ số chia Train/Val cố định để mọi mô hình dùng chung một bộ chia
SPLIT_INDICES_PATH = PROCESSED_DATA_DIR / "split_indices.npz"

# Đường dẫn mặc định cho bảng tổng hợp huấn luyện và đánh giá
TRAINING_SUMMARY_CSV = LOGS_DIR / "training_summary.csv"
TRAINING_SUMMARY_JSON = LOGS_DIR / "training_summary.json"
EVALUATION_SUMMARY_CSV = LOGS_DIR / "evaluation_comparison.csv"
EVALUATION_SUMMARY_JSON = LOGS_DIR / "evaluation_comparison.json"

# Cấu hình mặc định cho các mô hình thử nghiệm
MODEL_ORDER = ("mlp", "baseline_cnn", "improved_cnn", "resnet_gap")
DEFAULT_TRAIN_CONFIGS = {
    "mlp": {
        "display_name": "MLP (Baseline)",
        "epochs": 12,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "optimizer": "adam",
        "use_augmentation": False,
        "aug_shear": 0.0,
        "label_smoothing": 0.0,
        "use_scheduler": False,
    },
    "baseline_cnn": {
        "display_name": "Baseline CNN",
        "epochs": 12,
        "lr": 1e-3,
        "weight_decay": 0.0,
        "optimizer": "adam",
        "use_augmentation": False,
        "aug_shear": 0.0,
        "label_smoothing": 0.0,
        "use_scheduler": False,
    },
    "improved_cnn": {
        "display_name": "Improved CNN",
        "epochs": 15,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "use_augmentation": True,
        "aug_shear": 0.0,
        "label_smoothing": 0.0,
        "use_scheduler": True,
    },
    "resnet_gap": {
        "display_name": "Mini-ResNet + GAP",
        "epochs": 15,
        "lr": 1.2e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "use_augmentation": True,
        "aug_shear": 10.0,
        "label_smoothing": 0.05,
        "use_scheduler": True,
    },
}
