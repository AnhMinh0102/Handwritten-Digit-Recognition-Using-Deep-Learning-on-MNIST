"""Xuất 4 mô hình PyTorch đã huấn luyện sang định dạng ONNX để chạy trên trình duyệt (Vercel).

Chạy:
    python -m src.export_onnx

Đầu ra:
    public/models/mlp.onnx
    public/models/baseline_cnn.onnx
    public/models/improved_cnn.onnx
    public/models/resnet_gap.onnx
    public/models/metadata.json
"""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.config import (
    BASE_DIR,
    CHECKPOINTS_DIR,
    EVALUATION_SUMMARY_JSON,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    MNIST_MEAN,
    MNIST_STD,
    MODEL_ORDER,
    NUM_CLASSES,
)
from src.model import MODEL_DISPLAY_NAMES, build_model, count_parameters

PUBLIC_MODELS_DIR = BASE_DIR / "public" / "models"


def _load_eval_metrics() -> Dict[str, Dict]:
    if not EVALUATION_SUMMARY_JSON.exists():
        return {}
    rows = json.loads(EVALUATION_SUMMARY_JSON.read_text(encoding="utf-8"))
    return {row["model_name"]: row for row in rows}


def export_all_models(opset_version: int = 17) -> None:
    PUBLIC_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    eval_map = _load_eval_metrics()
    device = torch.device("cpu")
    dummy_input = torch.randn(1, IMAGE_CHANNELS, IMAGE_SIZE[0], IMAGE_SIZE[1], device=device)

    models_meta: List[Dict] = []

    for model_name in MODEL_ORDER:
        ckpt_path = CHECKPOINTS_DIR / f"{model_name}_best.pth"
        if not ckpt_path.exists():
            print(f"[SKIP] Không tìm thấy {ckpt_path}")
            continue

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = build_model(model_name, num_classes=ckpt.get("num_classes", NUM_CLASSES))
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        model.eval()

        onnx_path = PUBLIC_MODELS_DIR / f"{model_name}.onnx"
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
        )

        # Verify exported ONNX graph if onnx package is installed
        try:
            import onnx

            onnx_model = onnx.load(str(onnx_path))
            onnx.checker.check_model(onnx_model)
            check_status = "checker OK"
        except Exception as exc:
            check_status = f"checker skipped ({exc})"

        # Compute reference output for smoke check
        with torch.no_grad():
            ref_logits = model(dummy_input).numpy().astype(np.float32)
        if not np.isfinite(ref_logits).all():
            raise RuntimeError(f"Logits không hữu hạn cho mô hình {model_name}")

        size_kb = onnx_path.stat().st_size / 1024.0
        ev = eval_map.get(model_name, {})
        meta = {
            "id": model_name,
            "display_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
            "path": f"./models/{model_name}.onnx",
            "num_params": count_parameters(model),
            "size_kb": round(size_kb, 1),
            "test_acc": ev.get("test_acc", ckpt.get("best_val_acc", 0.0)),
            "macro_f1": ev.get("macro_f1"),
            "num_errors": ev.get("num_errors"),
            "test_loss": ev.get("test_loss"),
            "use_augmentation": bool(ckpt.get("use_augmentation", False)),
            "label_smoothing": float(ckpt.get("label_smoothing", 0.0)),
        }
        models_meta.append(meta)
        print(
            f"[OK] {meta['display_name']:<18} -> {onnx_path.name:<18} "
            f"({size_kb:7.1f} KB | {check_status})"
        )

    # Pick highest test_acc model as default
    default_id = (
        max(models_meta, key=lambda m: (m["test_acc"], -(m["test_loss"] or 0.0)))["id"]
        if models_meta
        else None
    )
    metadata = {
        "image_size": list(IMAGE_SIZE),
        "mnist_mean": float(MNIST_MEAN[0]),
        "mnist_std": float(MNIST_STD[0]),
        "num_classes": NUM_CLASSES,
        "default_model": default_id,
        "opset_version": opset_version,
        "models": models_meta,
    }
    meta_path = PUBLIC_MODELS_DIR / "metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    total_mb = sum(m["size_kb"] for m in models_meta) / 1024.0
    print(f"\n-> Đã lưu metadata: {meta_path}")
    print(f"-> Tổng dung lượng 4 tệp ONNX: {total_mb:.2f} MB (mặc định: {default_id})")


if __name__ == "__main__":
    export_all_models()
