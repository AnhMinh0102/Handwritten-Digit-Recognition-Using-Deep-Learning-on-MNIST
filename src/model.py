"""Định nghĩa 4 kiến trúc mô hình so sánh cho bài toán nhận diện chữ số MNIST.

1. MLP (Baseline): mạng fully-connected làm mốc so sánh phi tích chập.
2. BaselineCNN: mạng CNN cơ bản (2 khối Conv-ReLU-MaxPool, không BatchNorm/Dropout).
3. ImprovedCNN: mạng CNN cải tiến (4 lớp Conv + BatchNorm + Dropout2d/Dropout).
4. MiniResNetGAP: kiến trúc Residual Block + Global Average Pooling (giảm mạnh tham số).
"""

from typing import Optional

import torch
import torch.nn as nn

from src.config import IMAGE_CHANNELS, NUM_CLASSES

MODEL_DISPLAY_NAMES = {
    "mlp": "MLP (Baseline)",
    "baseline_cnn": "Baseline CNN",
    "improved_cnn": "Improved CNN",
    "resnet_gap": "Mini-ResNet + GAP",
}


class MLPBaseline(nn.Module):
    """Mạng nơ-ron đa tầng (MLP) làm mốc đối chứng với CNN."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(IMAGE_CHANNELS * 28 * 28, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def get_gradcam_target_layer(self) -> Optional[nn.Module]:
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class BaselineCNN(nn.Module):
    """Mạng CNN cơ bản: 2 khối Conv-ReLU-MaxPool + 2 lớp Linear."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(IMAGE_CHANNELS, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 28x28 -> 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def get_gradcam_target_layer(self) -> Optional[nn.Module]:
        # Conv2d(16, 32, 3) ở độ phân giải 14x14
        return self.features[3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class ImprovedCNN(nn.Module):
    """Mạng CNN cải tiến: 2 khối Conv đôi + BatchNorm2d + Dropout2d + BatchNorm1d + Dropout."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: (1, 28, 28) -> (32, 14, 14)
            nn.Conv2d(IMAGE_CHANNELS, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.20),
            # Block 2: (32, 14, 14) -> (64, 7, 7)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.40),
            nn.Linear(256, num_classes),
        )

    def get_gradcam_target_layer(self) -> Optional[nn.Module]:
        # Conv2d(64, 64, 3) cuối cùng ở độ phân giải 14x14
        return self.features[11]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class ResidualBlock(nn.Module):
    """Khối Residual cơ bản với skip connection (hỗ trợ giảm kích thước bằng stride=2)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.drop = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return self.drop(out)


class MiniResNetGAP(nn.Module):
    """Mini-ResNet kết hợp Global Average Pooling: nhẹ hơn ~4x so với ImprovedCNN."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(IMAGE_CHANNELS, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock(32, 32, stride=1, dropout_p=0.10)  # 28x28
        self.layer2 = ResidualBlock(32, 64, stride=2, dropout_p=0.15)  # 14x14
        self.layer3 = ResidualBlock(64, 96, stride=2, dropout_p=0.20)  # 7x7
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(96, num_classes),
        )

    def get_gradcam_target_layer(self) -> Optional[nn.Module]:
        # Đầu ra khối residual cuối ở độ phân giải 7x7
        return self.layer3.conv2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.gap(x)
        return self.classifier(x)


def build_model(model_name: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    """Khởi tạo mô hình theo tên định danh."""
    key = model_name.strip().lower()
    if key == "mlp":
        return MLPBaseline(num_classes=num_classes)
    if key == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)
    if key == "improved_cnn":
        return ImprovedCNN(num_classes=num_classes)
    if key == "resnet_gap":
        return MiniResNetGAP(num_classes=num_classes)
    raise ValueError(
        f"Tên mô hình không hợp lệ: '{model_name}'. "
        f"Chỉ hỗ trợ: {list(MODEL_DISPLAY_NAMES.keys())}"
    )


def count_parameters(model: nn.Module) -> int:
    """Đếm tổng số tham số có thể huấn luyện của mô hình."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


if __name__ == "__main__":
    dummy = torch.randn(4, IMAGE_CHANNELS, 28, 28)
    for name in MODEL_DISPLAY_NAMES:
        net = build_model(name)
        out = net(dummy)
        cam_layer = net.get_gradcam_target_layer()
        print(
            f"{MODEL_DISPLAY_NAMES[name]:<18} | params={count_parameters(net):>9,} "
            f"| output={tuple(out.shape)} | gradcam={type(cam_layer).__name__}"
        )
