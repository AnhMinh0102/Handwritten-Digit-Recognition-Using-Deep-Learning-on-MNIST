"""Module suy luận (inference) và tiền xử lý ảnh đầu vào cho ứng dụng giao diện.

Hỗ trợ:
- Nạp từng mô hình riêng lẻ (`mlp`, `baseline_cnn`, `improved_cnn`) hoặc mô hình tốt nhất.
- Tiền xử lý ảnh vẽ tay / ảnh tải lên đúng chuẩn MNIST:
  chuyển ảnh xám, tự đảo màu nếu nền sáng, cắt vùng chữ, giữ tỉ lệ,
  căn giữa theo trọng tâm trên khung 28x28 và chuẩn hóa pixel.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from src.config import (
    BEST_MODEL_PATH,
    CHECKPOINTS_DIR,
    EVALUATION_SUMMARY_JSON,
    IMAGE_SIZE,
    MNIST_MEAN,
    MNIST_STD,
    MODEL_ORDER,
    NUM_CLASSES,
)
from src.model import MODEL_DISPLAY_NAMES, build_model


def _to_grayscale_array(image: Image.Image) -> np.ndarray:
    """Chuyển PIL Image (RGB, RGBA, L, ...) sang mảng numpy uint8 2D (nền hợp lý)."""
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        # Ước lượng màu chữ ở vùng không trong suốt để chọn nền đối lập
        alpha = np.asarray(rgba.getchannel("A"))
        rgb = np.asarray(rgba.convert("RGB"), dtype=np.float32)
        fg_mask = alpha > 20
        if fg_mask.any():
            fg_mean = rgb[fg_mask].mean()
            bg_color = (0, 0, 0, 255) if fg_mean > 127 else (255, 255, 255, 255)
        else:
            bg_color = (0, 0, 0, 255)
        bg = Image.new("RGBA", rgba.size, bg_color)
        gray = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray = image.convert("L")
    return np.asarray(gray, dtype=np.uint8)


def _center_by_mass(canvas_28x28: np.ndarray) -> np.ndarray:
    """Dịch chuyển chữ số để trọng tâm cường độ pixel nằm giữa khung 28x28 (giống MNIST)."""
    weights = canvas_28x28.astype(np.float32)
    total_mass = weights.sum()
    if total_mass <= 1e-6:
        return canvas_28x28

    h, w = weights.shape
    ys, xs = np.indices((h, w), dtype=np.float32)
    cy = float((ys * weights).sum() / total_mass)
    cx = float((xs * weights).sum() / total_mass)

    shift_y = int(round((h - 1) / 2.0 - cy))
    shift_x = int(round((w - 1) / 2.0 - cx))

    shifted = np.zeros_like(canvas_28x28)
    src_y0 = max(0, -shift_y)
    src_y1 = min(h, h - shift_y)
    src_x0 = max(0, -shift_x)
    src_x1 = min(w, w - shift_x)

    dst_y0 = max(0, shift_y)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = max(0, shift_x)
    dst_x1 = dst_x0 + (src_x1 - src_x0)

    if src_y1 > src_y0 and src_x1 > src_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = canvas_28x28[src_y0:src_y1, src_x0:src_x1]
    return shifted


def preprocess_image_for_mnist(
    image: Image.Image,
    mean: Tuple[float, ...] = MNIST_MEAN,
    std: Tuple[float, ...] = MNIST_STD,
    target_size: Tuple[int, int] = IMAGE_SIZE,
) -> Tuple[torch.Tensor, Image.Image, bool]:
    """Tiền xử lý ảnh đầu vào để đưa vào mô hình CNN/MLP.

    Trả về:
        - tensor: shape (1, 1, 28, 28), dtype float32 đã chuẩn hóa.
        - preview: PIL Image 28x28 (chế độ 'L', nền đen chữ trắng) trước chuẩn hóa.
        - is_empty: True nếu ảnh trống (không có nét vẽ nào).
    """
    arr = _to_grayscale_array(image)

    # Nếu nền sáng (ví dụ ảnh chụp giấy trắng mực đen), đảo màu về nền đen chữ trắng
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(border.mean()) > 127.0:
        arr = 255 - arr

    # Loại bỏ nhiễu nền nhẹ
    arr = np.where(arr < 20, 0, arr).astype(np.uint8)
    coords = np.argwhere(arr > 25)
    if coords.size == 0:
        blank = np.zeros(target_size, dtype=np.uint8)
        preview = Image.fromarray(blank, mode="L")
        tensor = torch.zeros((1, 1, target_size[0], target_size[1]), dtype=torch.float32)
        tensor = (tensor - mean[0]) / std[0]
        return tensor, preview, True

    # Cắt sát vùng chữ số với biên an toàn nhỏ
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0) + 1
    cropped = arr[y_min:y_max, x_min:x_max]

    # Co giãn giữ nguyên tỉ lệ khung hình sao cho cạnh dài nhất bằng 20px (chuẩn MNIST)
    h, w = cropped.shape
    max_side = max(h, w)
    fit_size = 20
    scale = fit_size / float(max_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    crop_pil = Image.fromarray(cropped, mode="L")
    resized = crop_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Dán vào giữa khung 28x28 nền đen rồi căn giữa theo trọng tâm pixel
    canvas = Image.new("L", (target_size[1], target_size[0]), color=0)
    paste_x = (target_size[1] - new_w) // 2
    paste_y = (target_size[0] - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))

    centered_arr = _center_by_mass(np.asarray(canvas, dtype=np.uint8))
    # Tăng nhẹ độ tương phản nếu nét quá mờ để khớp cường độ MNIST
    max_val = int(centered_arr.max())
    if 0 < max_val < 220:
        centered_arr = np.clip(centered_arr.astype(np.float32) * (255.0 / max_val), 0, 255).astype(np.uint8)

    preview = Image.fromarray(centered_arr, mode="L")
    tensor = torch.from_numpy(centered_arr.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    tensor = (tensor - mean[0]) / std[0]
    return tensor, preview, False


def _apply_jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Chuyển bản đồ nhiệt [0, 1] 2D sang ảnh RGB uint8 kiểu Jet (thuần NumPy, cực nhanh)."""
    x = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def create_gradcam_overlay(
    preview_28x28: Image.Image,
    heatmap_28x28: np.ndarray,
    alpha: float = 0.55,
) -> Image.Image:
    """Chồng bản đồ nhiệt Grad-CAM lên ảnh xám 28x28 để trực quan hóa vùng CNN chú ý."""
    gray = np.asarray(preview_28x28.convert("L"), dtype=np.float32)
    base_rgb = np.stack([gray, gray, gray], axis=-1)
    color_rgb = _apply_jet_colormap(heatmap_28x28).astype(np.float32)
    blended = (1.0 - alpha) * base_rgb + alpha * color_rgb
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


def load_evaluation_metrics() -> Dict[str, Dict]:
    """Đọc kết quả đánh giá trên tập Test (nếu có) để hiển thị trên giao diện."""
    if not EVALUATION_SUMMARY_JSON.exists():
        return {}
    rows = json.loads(EVALUATION_SUMMARY_JSON.read_text(encoding="utf-8"))
    return {row["model_name"]: row for row in rows}


def get_available_models() -> List[str]:
    """Trả về danh sách các mô hình đã có tệp trọng số trong outputs/checkpoints/."""
    return [name for name in MODEL_ORDER if (CHECKPOINTS_DIR / f"{name}_best.pth").exists()]


class DigitPredictor:
    """Nạp một checkpoint và thực hiện dự đoán chữ số từ PIL Image hoặc đường dẫn ảnh."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else BEST_MODEL_PATH
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy tệp trọng số: {self.checkpoint_path}. "
                "Hãy chạy `python -m src.train` trước."
            )

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model_name: str = checkpoint["model_name"]
        self.display_name: str = checkpoint.get(
            "display_name", MODEL_DISPLAY_NAMES.get(self.model_name, self.model_name)
        )
        self.mean: Tuple[float, ...] = tuple(checkpoint.get("mnist_mean", MNIST_MEAN))
        self.std: Tuple[float, ...] = tuple(checkpoint.get("mnist_std", MNIST_STD))
        self.image_size: Tuple[int, int] = tuple(checkpoint.get("image_size", IMAGE_SIZE))
        self.num_classes: int = int(checkpoint.get("num_classes", NUM_CLASSES))
        self.best_val_acc: float = float(checkpoint.get("best_val_acc", 0.0))

        self.model = build_model(self.model_name, num_classes=self.num_classes)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_tensor(self, tensor: torch.Tensor) -> Tuple[int, float, List[float]]:
        """Dự đoán trực tiếp từ tensor (1, 1, 28, 28) đã chuẩn hóa."""
        logits = self.model(tensor.to(self.device))
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_digit = int(probs.argmax())
        confidence = float(probs[pred_digit])
        return pred_digit, confidence, probs.tolist()

    def compute_gradcam(
        self,
        tensor: torch.Tensor,
        class_idx: Optional[int] = None,
        method: str = "gradcam",
    ) -> Optional[np.ndarray]:
        """Tính bản đồ nhiệt CAM [0, 1] kích thước 28x28 (trả None với MLP).

        Hỗ trợ:
        - "gradcam": Grad-CAM chuẩn (Selvaraju et al., ICCV 2017).
        - "layercam": LayerCAM (Jiang et al., IEEE TIP 2021) — giữ trọng số gradient
          theo từng vị trí không gian, tránh triệt tiêu dấu trên mạng không có GAP.
        """
        target_layer = (
            self.model.get_gradcam_target_layer()
            if hasattr(self.model, "get_gradcam_target_layer")
            else None
        )
        if target_layer is None:
            return None

        activations: List[torch.Tensor] = []
        gradients: List[torch.Tensor] = []

        def _fwd_hook(_module, _inp, out):
            activations.append(out.detach())
            out.register_hook(lambda grad: gradients.append(grad.detach()))

        h_fwd = target_layer.register_forward_hook(_fwd_hook)
        try:
            self.model.zero_grad(set_to_none=True)
            x = tensor.to(self.device).detach().requires_grad_(True)
            with torch.enable_grad():
                logits = self.model(x)
                if class_idx is None:
                    class_idx = int(logits.argmax(dim=1).item())
                score = logits[0, class_idx]
                score.backward()

            if not activations or not gradients:
                return None

            act = activations[0]  # (1, C, H, W)
            grad = gradients[-1]  # (1, C, H, W)
            if method == "layercam":
                cam = (F.relu(grad) * F.relu(act)).sum(dim=1, keepdim=True)
            else:
                weights = grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
                cam = (weights * act).sum(dim=1, keepdim=True)
                cam = F.relu(cam)
            cam = F.interpolate(
                cam,
                size=self.image_size,
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros(self.image_size, dtype=np.float32)
            return cam_np
        finally:
            h_fwd.remove()
            self.model.zero_grad(set_to_none=True)

    def get_gradcam_overlay(
        self,
        preview_28x28: Image.Image,
        tensor: torch.Tensor,
        class_idx: Optional[int] = None,
        method: str = "layercam",
    ) -> Optional[Image.Image]:
        """Trả về PIL Image RGB (28x28) đã chồng bản đồ nhiệt CAM, hoặc None với MLP."""
        heatmap = self.compute_gradcam(tensor, class_idx=class_idx, method=method)
        if heatmap is None:
            return None
        return create_gradcam_overlay(preview_28x28, heatmap)

    def predict_image(self, image: Image.Image) -> Dict:
        """Tiền xử lý và dự đoán chữ số từ PIL Image."""
        tensor, preview, is_empty = preprocess_image_for_mnist(
            image=image,
            mean=self.mean,
            std=self.std,
            target_size=self.image_size,
        )
        if is_empty:
            return {
                "model_name": self.model_name,
                "display_name": self.display_name,
                "is_empty": True,
                "predicted_digit": None,
                "confidence": 0.0,
                "probabilities": [0.0] * self.num_classes,
                "preview_image": preview,
            }

        pred_digit, confidence, probs = self.predict_tensor(tensor)
        return {
            "model_name": self.model_name,
            "display_name": self.display_name,
            "is_empty": False,
            "predicted_digit": pred_digit,
            "confidence": confidence,
            "probabilities": probs,
            "preview_image": preview,
        }

    def predict_file(self, image_path: Union[str, Path]) -> Dict:
        """Mở tệp ảnh từ đĩa và thực hiện nhận diện."""
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img).copy()
        return self.predict_image(img)


class MultiModelPredictor:
    """Quản lý cả 3 mô hình đã huấn luyện để chuyển đổi tức thì và so sánh trên giao diện."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metrics = load_evaluation_metrics()
        self.available_models = get_available_models()
        if not self.available_models:
            raise FileNotFoundError(
                f"Không tìm thấy mô hình nào trong {CHECKPOINTS_DIR}. "
                "Hãy chạy `python -m src.train` trước."
            )

        self.predictors: Dict[str, DigitPredictor] = {}
        for name in self.available_models:
            ckpt_path = CHECKPOINTS_DIR / f"{name}_best.pth"
            self.predictors[name] = DigitPredictor(checkpoint_path=ckpt_path, device=self.device)

    def get_model_label(self, model_name: str) -> str:
        base = self.predictors[model_name].display_name
        if model_name in self.metrics:
            test_acc = self.metrics[model_name]["test_acc"] * 100.0
            return f"{base} (Test: {test_acc:.2f}%)"
        return base

    def get_default_model(self) -> str:
        # Ưu tiên mô hình có Test Accuracy cao nhất nếu đã đánh giá
        if self.metrics:
            ranked = [
                name for name in self.available_models if name in self.metrics
            ]
            if ranked:
                return max(
                    ranked,
                    key=lambda n: (
                        self.metrics[n]["test_acc"],
                        -self.metrics[n]["test_loss"],
                    ),
                )
        if "improved_cnn" in self.predictors:
            return "improved_cnn"
        return self.available_models[-1]

    def predict_all(self, image: Image.Image) -> Tuple[Dict[str, Dict], Image.Image, bool]:
        """Tiền xử lý ảnh một lần và chạy suy luận trên tất cả các mô hình khả dụng."""
        tensor, preview, is_empty = preprocess_image_for_mnist(image)
        results: Dict[str, Dict] = {}

        for name, predictor in self.predictors.items():
            if is_empty:
                results[name] = {
                    "model_name": name,
                    "display_name": predictor.display_name,
                    "is_empty": True,
                    "predicted_digit": None,
                    "confidence": 0.0,
                    "probabilities": [0.0] * NUM_CLASSES,
                    "preview_image": preview,
                    "gradcam_overlay": None,
                }
            else:
                pred_digit, confidence, probs = predictor.predict_tensor(tensor)
                gradcam_overlay = predictor.get_gradcam_overlay(
                    preview_28x28=preview,
                    tensor=tensor,
                    class_idx=pred_digit,
                )
                results[name] = {
                    "model_name": name,
                    "display_name": predictor.display_name,
                    "is_empty": False,
                    "predicted_digit": pred_digit,
                    "confidence": confidence,
                    "probabilities": probs,
                    "preview_image": preview,
                    "gradcam_overlay": gradcam_overlay,
                }
        return results, preview, is_empty


if __name__ == "__main__":
    from torchvision import datasets
    from src.config import RAW_DATA_DIR

    suite = MultiModelPredictor()
    test_ds = datasets.MNIST(root=RAW_DATA_DIR, train=False, download=False)

    print(f"Thiết bị suy luận: {suite.device}")
    print(f"Mô hình khả dụng : {[suite.get_model_label(m) for m in suite.available_models]}")
    print("\nKiểm tra dự đoán trên 10 mẫu Test đầu tiên (và 1 ảnh đảo nền sáng):")

    for idx in range(10):
        pil_img, true_lbl = test_ds[idx]
        results, _, _ = suite.predict_all(pil_img)
        summary = " | ".join(
            f"{m}: {r['predicted_digit']} ({r['confidence'] * 100:5.1f}%)"
            for m, r in results.items()
        )
        print(f"Mẫu #{idx} (nhãn thật={true_lbl}) -> {summary}")

    # Kiểm tra thêm trường hợp ảnh nền trắng chữ đen (giống ảnh chụp/Paint)
    sample_img, sample_lbl = test_ds[0]
    inverted = ImageOps.invert(sample_img)
    inv_results, _, is_empty = suite.predict_all(inverted)
    best_name = suite.get_default_model()
    best_res = inv_results[best_name]
    print(
        f"\nKiểm tra ảnh đảo nền trắng (nhãn thật={sample_lbl}): "
        f"is_empty={is_empty}, {best_res['display_name']} đoán {best_res['predicted_digit']} "
        f"({best_res['confidence'] * 100:.1f}%)"
    )
