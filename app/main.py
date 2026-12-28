"""Ứng dụng giao diện Desktop (Tkinter) nhận diện chữ số viết tay MNIST.

Chạy ứng dụng:
    python -m app.main
"""

import ctypes
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional

from PIL import Image, ImageDraw, ImageOps, ImageTk

from src.predict import MultiModelPredictor

CANVAS_SIZE = 280
PREVIEW_SIZE = 104
PROB_BAR_WIDTH = 260
PROB_BAR_HEIGHT = 17
CONFIDENCE_THRESHOLD = 0.60


class DigitRecognizerApp:
    """Giao diện vẽ/tải ảnh chữ số viết tay và so sánh cả 3 mô hình trực tiếp."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Nhận diện chữ số viết tay MNIST — Demo 3 mô hình AI")
        self.root.resizable(False, False)
        self.root.configure(bg="#F5F7FA")

        self.predictor_suite = MultiModelPredictor()
        self.model_order: List[str] = self.predictor_suite.available_models
        self.label_to_model: Dict[str, str] = {
            self.predictor_suite.get_model_label(name): name for name in self.model_order
        }
        self.selected_model_name: str = self.predictor_suite.get_default_model()
        self.last_results: Optional[Dict[str, Dict]] = None

        # Ảnh nội bộ đồng bộ pixel với canvas vẽ (nền đen chữ trắng)
        self.draw_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw_ctx = ImageDraw.Draw(self.draw_image)
        self.uploaded_image: Optional[Image.Image] = None
        self.uploaded_photo: Optional[ImageTk.PhotoImage] = None
        self.preview_photo: Optional[ImageTk.PhotoImage] = None
        self.gradcam_photo: Optional[ImageTk.PhotoImage] = None
        self.last_x: Optional[int] = None
        self.last_y: Optional[int] = None

        # Biến giao diện
        self.brush_size = tk.IntVar(value=20)
        self.auto_predict = tk.BooleanVar(value=True)
        self.model_label_var = tk.StringVar(
            value=self.predictor_suite.get_model_label(self.selected_model_name)
        )
        self.pred_digit_var = tk.StringVar(value="—")
        self.pred_conf_var = tk.StringVar(value="Hãy vẽ chữ số hoặc tải ảnh lên")
        self.status_var = tk.StringVar(
            value=f"Sẵn sàng | Thiết bị suy luận: {self.predictor_suite.device}"
        )

        self._build_ui()
        self._draw_prob_bars([0.0] * 10, None)
        self._update_comparison_table(None)

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # Header
        header = tk.Frame(self.root, bg="#1F3A5F", padx=18, pady=12)
        header.pack(fill="x")
        tk.Label(
            header,
            text="NHẬN DIỆN CHỮ SỐ VIẾT TAY MNIST (0–9)",
            bg="#1F3A5F",
            fg="#FFFFFF",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            header,
            text="So sánh trực tiếp: MLP  •  Baseline CNN  •  Improved CNN  •  Mini-ResNet + GAP  |  Giải thích Grad-CAM",
            bg="#1F3A5F",
            fg="#D6E4F0",
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        # Main container
        body = tk.Frame(self.root, bg="#F5F7FA", padx=16, pady=14)
        body.pack(fill="both", expand=True)

        # ---- CỘT TRÁI: VÙNG VẼ & ĐIỀU KHIỂN ----
        left = tk.Frame(body, bg="#F5F7FA")
        left.grid(row=0, column=0, sticky="n", padx=(0, 18))

        tk.Label(
            left,
            text="Bảng vẽ chữ số (dùng chuột trái để vẽ)",
            bg="#F5F7FA",
            fg="#243B53",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        canvas_frame = tk.Frame(left, bg="#1F3A5F", padx=2, pady=2)
        canvas_frame.pack()
        self.canvas = tk.Canvas(
            canvas_frame,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="#000000",
            cursor="crosshair",
            highlightthickness=0,
        )
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self._on_draw_start)
        self.canvas.bind("<B1-Motion>", self._on_draw_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_draw_end)

        # Slider độ dày nét & tự nhận diện
        brush_row = tk.Frame(left, bg="#F5F7FA")
        brush_row.pack(fill="x", pady=(10, 4))
        tk.Label(
            brush_row,
            text="Độ dày nét:",
            bg="#F5F7FA",
            fg="#334E68",
            font=("Segoe UI", 9),
        ).pack(side="left")
        ttk.Scale(
            brush_row,
            from_=10,
            to=30,
            orient="horizontal",
            variable=self.brush_size,
            length=120,
        ).pack(side="left", padx=8)
        tk.Label(
            brush_row,
            textvariable=self.brush_size,
            bg="#F5F7FA",
            fg="#1F3A5F",
            font=("Segoe UI", 9, "bold"),
            width=3,
        ).pack(side="left")
        tk.Label(brush_row, text="px", bg="#F5F7FA", fg="#334E68", font=("Segoe UI", 9)).pack(
            side="left"
        )

        tk.Checkbutton(
            left,
            text="Tự nhận diện ngay khi nhả chuột",
            variable=self.auto_predict,
            bg="#F5F7FA",
            activebackground="#F5F7FA",
            fg="#334E68",
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(0, 8))

        # Các nút chức năng chính
        btn_row = tk.Frame(left, bg="#F5F7FA")
        btn_row.pack(fill="x", pady=(0, 8))
        tk.Button(
            btn_row,
            text="Nhận diện",
            command=self.predict_current,
            bg="#2E7D32",
            fg="#FFFFFF",
            activebackground="#256628",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="left", expand=True, fill="x", padx=(0, 6))
        tk.Button(
            btn_row,
            text="Xóa bảng",
            command=self.clear_canvas,
            bg="#D9534F",
            fg="#FFFFFF",
            activebackground="#C0392B",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="left", expand=True, fill="x")

        tk.Button(
            left,
            text="Tải ảnh chữ số từ máy (PNG / JPG / BMP)",
            command=self.load_image_file,
            bg="#1F3A5F",
            fg="#FFFFFF",
            activebackground="#162C49",
            activeforeground="#FFFFFF",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=6,
            cursor="hand2",
        ).pack(fill="x", pady=(0, 12))

        # Chọn mô hình chính hiển thị
        tk.Label(
            left,
            text="Mô hình hiển thị chính:",
            bg="#F5F7FA",
            fg="#243B53",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 4))
        model_combo = ttk.Combobox(
            left,
            textvariable=self.model_label_var,
            values=list(self.label_to_model.keys()),
            state="readonly",
            font=("Segoe UI", 9),
        )
        model_combo.pack(fill="x")
        model_combo.bind("<<ComboboxSelected>>", self._on_model_changed)

        # ---- CỘT PHẢI: KẾT QUẢ & BIỂU ĐỒ ----
        right = tk.Frame(body, bg="#F5F7FA")
        right.grid(row=0, column=1, sticky="n")

        # Khung kết quả dự đoán + ảnh preview 28x28
        top_result = tk.Frame(right, bg="#FFFFFF", bd=1, relief="solid", padx=14, pady=10)
        top_result.pack(fill="x", pady=(0, 10))

        result_text_col = tk.Frame(top_result, bg="#FFFFFF")
        result_text_col.pack(side="left", fill="both", expand=True, padx=(0, 12))
        tk.Label(
            result_text_col,
            text="Kết quả dự đoán",
            bg="#FFFFFF",
            fg="#627D98",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        self.pred_digit_label = tk.Label(
            result_text_col,
            textvariable=self.pred_digit_var,
            bg="#FFFFFF",
            fg="#1F3A5F",
            font=("Segoe UI", 40, "bold"),
        )
        self.pred_digit_label.pack(anchor="w", pady=(0, 0))
        self.pred_conf_label = tk.Label(
            result_text_col,
            textvariable=self.pred_conf_var,
            bg="#FFFFFF",
            fg="#334E68",
            font=("Segoe UI", 9),
            wraplength=175,
            justify="left",
        )
        self.pred_conf_label.pack(anchor="w")

        # Ô preview 28x28 + ô Grad-CAM cạnh nhau
        visuals_col = tk.Frame(top_result, bg="#FFFFFF")
        visuals_col.pack(side="right")

        preview_col = tk.Frame(visuals_col, bg="#FFFFFF")
        preview_col.pack(side="left", padx=(0, 10))
        tk.Label(
            preview_col,
            text="Đầu vào 28×28",
            bg="#FFFFFF",
            fg="#627D98",
            font=("Segoe UI", 8, "bold"),
        ).pack(pady=(0, 3))
        preview_border = tk.Frame(preview_col, bg="#829AB1", padx=1, pady=1)
        preview_border.pack()
        self.preview_canvas = tk.Canvas(
            preview_border,
            width=PREVIEW_SIZE,
            height=PREVIEW_SIZE,
            bg="#000000",
            highlightthickness=0,
        )
        self.preview_canvas.pack()

        gradcam_col = tk.Frame(visuals_col, bg="#FFFFFF")
        gradcam_col.pack(side="left")
        tk.Label(
            gradcam_col,
            text="Grad-CAM / LayerCAM",
            bg="#FFFFFF",
            fg="#627D98",
            font=("Segoe UI", 8, "bold"),
        ).pack(pady=(0, 3))
        gradcam_border = tk.Frame(gradcam_col, bg="#829AB1", padx=1, pady=1)
        gradcam_border.pack()
        self.gradcam_canvas = tk.Canvas(
            gradcam_border,
            width=PREVIEW_SIZE,
            height=PREVIEW_SIZE,
            bg="#102A43",
            highlightthickness=0,
        )
        self.gradcam_canvas.pack()

        # Biểu đồ xác suất 0-9
        prob_card = tk.Frame(right, bg="#FFFFFF", bd=1, relief="solid", padx=14, pady=10)
        prob_card.pack(fill="x", pady=(0, 10))
        tk.Label(
            prob_card,
            text="Phân bố xác suất dự đoán (0–9)",
            bg="#FFFFFF",
            fg="#243B53",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 6))
        self.prob_canvas = tk.Canvas(
            prob_card,
            width=360,
            height=10 * (PROB_BAR_HEIGHT + 4),
            bg="#FFFFFF",
            highlightthickness=0,
        )
        self.prob_canvas.pack()

        # Bảng so sánh các mô hình trên cùng ảnh
        cmp_card = tk.Frame(right, bg="#FFFFFF", bd=1, relief="solid", padx=12, pady=8)
        cmp_card.pack(fill="x")
        tk.Label(
            cmp_card,
            text=f"So sánh nhanh cả {len(self.model_order)} mô hình trên ảnh hiện tại",
            bg="#FFFFFF",
            fg="#243B53",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(0, 5))

        self.cmp_labels: Dict[str, tk.Label] = {}
        for name in self.model_order:
            row = tk.Frame(cmp_card, bg="#FFFFFF")
            row.pack(fill="x", pady=1)
            display = self.predictor_suite.predictors[name].display_name
            tk.Label(
                row,
                text=display,
                bg="#FFFFFF",
                fg="#334E68",
                font=("Segoe UI", 9),
                width=18,
                anchor="w",
            ).pack(side="left")
            val_lbl = tk.Label(
                row,
                text="—",
                bg="#FFFFFF",
                fg="#1F3A5F",
                font=("Segoe UI", 9, "bold"),
                anchor="e",
            )
            val_lbl.pack(side="right")
            self.cmp_labels[name] = val_lbl

        # Thanh trạng thái dưới cùng
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg="#E4EAF1",
            fg="#334E68",
            font=("Segoe UI", 8),
            anchor="w",
            padx=14,
            pady=5,
        )
        status_bar.pack(fill="x")

    # ---- XỬ LÝ VẼ CHUỘT ----
    def _paint_point(self, x: int, y: int) -> None:
        r = max(2, self.brush_size.get() // 2)
        self.canvas.create_oval(
            x - r, y - r, x + r, y + r, fill="#FFFFFF", outline="#FFFFFF"
        )
        self.draw_ctx.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def _on_draw_start(self, event: tk.Event) -> None:
        if self.uploaded_image is not None:
            self.clear_canvas()
        self.last_x, self.last_y = event.x, event.y
        self._paint_point(event.x, event.y)

    def _on_draw_move(self, event: tk.Event) -> None:
        if self.last_x is None or self.last_y is None:
            return
        width = max(4, self.brush_size.get())
        self.canvas.create_line(
            self.last_x,
            self.last_y,
            event.x,
            event.y,
            fill="#FFFFFF",
            width=width,
            capstyle=tk.ROUND,
            smooth=True,
        )
        self.draw_ctx.line(
            [self.last_x, self.last_y, event.x, event.y],
            fill=255,
            width=width,
        )
        self._paint_point(event.x, event.y)
        self.last_x, self.last_y = event.x, event.y

    def _on_draw_end(self, _event: tk.Event) -> None:
        self.last_x, self.last_y = None, None
        if self.auto_predict.get():
            self.predict_current()

    # ---- CÁC TÁC VỤ CHÍNH ----
    def clear_canvas(self) -> None:
        self.canvas.delete("all")
        self.draw_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw_ctx = ImageDraw.Draw(self.draw_image)
        self.uploaded_image = None
        self.uploaded_photo = None
        self.last_results = None
        self.preview_canvas.delete("all")
        self.gradcam_canvas.delete("all")
        self.gradcam_photo = None
        self.pred_digit_var.set("—")
        self.pred_digit_label.configure(fg="#1F3A5F")
        self.pred_conf_var.set("Hãy vẽ chữ số hoặc tải ảnh lên")
        self.pred_conf_label.configure(fg="#334E68")
        self._draw_prob_bars([0.0] * 10, None)
        self._update_comparison_table(None)
        self.status_var.set(f"Đã xóa bảng | Thiết bị suy luận: {self.predictor_suite.device}")

    def load_image_file(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh chữ số viết tay",
            filetypes=[
                ("Tệp ảnh", "*.png;*.jpg;*.jpeg;*.bmp;*.webp"),
                ("Tất cả tệp", "*.*"),
            ],
        )
        if not file_path:
            return

        try:
            with Image.open(file_path) as img:
                loaded = ImageOps.exif_transpose(img).copy()
        except Exception as exc:
            messagebox.showerror("Không mở được ảnh", f"Chi tiết lỗi:\n{exc}")
            return

        self.uploaded_image = loaded
        display_img = ImageOps.contain(loaded.convert("RGB"), (CANVAS_SIZE, CANVAS_SIZE))
        bg = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), color=(0, 0, 0))
        paste_x = (CANVAS_SIZE - display_img.width) // 2
        paste_y = (CANVAS_SIZE - display_img.height) // 2
        bg.paste(display_img, (paste_x, paste_y))

        self.canvas.delete("all")
        self.uploaded_photo = ImageTk.PhotoImage(bg)
        self.canvas.create_image(0, 0, anchor="nw", image=self.uploaded_photo)
        self.status_var.set(f"Đã tải ảnh: {Path(file_path).name}")
        self.predict_current()

    def _on_model_changed(self, _event: tk.Event) -> None:
        label = self.model_label_var.get()
        self.selected_model_name = self.label_to_model[label]
        if self.last_results is not None:
            self._render_selected_result()
            self._update_comparison_table(self.last_results)

    def predict_current(self) -> None:
        source_image = self.uploaded_image if self.uploaded_image is not None else self.draw_image
        results, preview, is_empty = self.predictor_suite.predict_all(source_image)
        self.last_results = results

        # Hiển thị ảnh 28x28 sau tiền xử lý
        enlarged = preview.resize((PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.NEAREST)
        self.preview_photo = ImageTk.PhotoImage(enlarged)
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(0, 0, anchor="nw", image=self.preview_photo)

        if is_empty:
            self.pred_digit_var.set("—")
            self.pred_digit_label.configure(fg="#1F3A5F")
            self.pred_conf_var.set("Chưa phát hiện nét vẽ nào.")
            self.pred_conf_label.configure(fg="#334E68")
            self.gradcam_canvas.delete("all")
            self._draw_prob_bars([0.0] * 10, None)
            self._update_comparison_table(None)
            return

        self._render_selected_result()
        self._update_comparison_table(results)

    def _render_selected_result(self) -> None:
        if not self.last_results:
            return
        res = self.last_results[self.selected_model_name]
        if res["is_empty"]:
            return
        digit = res["predicted_digit"]
        conf = res["confidence"]
        conf_pct = conf * 100.0
        is_low_conf = conf < CONFIDENCE_THRESHOLD

        self.pred_digit_var.set(str(digit))
        if is_low_conf:
            self.pred_digit_label.configure(fg="#D97706")
            self.pred_conf_label.configure(fg="#B45309")
            self.pred_conf_var.set(
                f"Độ tin cậy: {conf_pct:.2f}%\n⚠ Nét vẽ chưa rõ, hãy viết lại!\nMô hình: {res['display_name']}"
            )
        else:
            self.pred_digit_label.configure(fg="#1F3A5F")
            self.pred_conf_label.configure(fg="#334E68")
            self.pred_conf_var.set(
                f"Độ tin cậy: {conf_pct:.2f}%\nMô hình: {res['display_name']}"
            )

        # Hiển thị bản đồ nhiệt Grad-CAM
        self.gradcam_canvas.delete("all")
        overlay = res.get("gradcam_overlay")
        if overlay is not None:
            cam_enlarged = overlay.resize(
                (PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.BILINEAR
            )
            self.gradcam_photo = ImageTk.PhotoImage(cam_enlarged)
            self.gradcam_canvas.create_image(0, 0, anchor="nw", image=self.gradcam_photo)
        else:
            self.gradcam_photo = None
            self.gradcam_canvas.create_text(
                PREVIEW_SIZE // 2,
                PREVIEW_SIZE // 2,
                text="Không áp dụng\ncho MLP",
                fill="#D6E4F0",
                font=("Segoe UI", 8),
                justify="center",
            )

        self._draw_prob_bars(res["probabilities"], digit)

    def _draw_prob_bars(self, probs: List[float], top_digit: Optional[int]) -> None:
        self.prob_canvas.delete("all")
        row_step = PROB_BAR_HEIGHT + 4
        bar_start_x = 26

        for d, p in enumerate(probs):
            y0 = d * row_step + 2
            y1 = y0 + PROB_BAR_HEIGHT - 2
            is_top = top_digit is not None and d == top_digit

            self.prob_canvas.create_text(
                10,
                (y0 + y1) / 2,
                text=str(d),
                font=("Segoe UI", 9, "bold" if is_top else "normal"),
                fill="#1B5E20" if is_top else "#334E68",
            )
            self.prob_canvas.create_rectangle(
                bar_start_x,
                y0,
                bar_start_x + PROB_BAR_WIDTH,
                y1,
                fill="#EDF2F7",
                outline="",
            )
            fill_w = max(0, int(round(p * PROB_BAR_WIDTH)))
            if fill_w > 0:
                self.prob_canvas.create_rectangle(
                    bar_start_x,
                    y0,
                    bar_start_x + fill_w,
                    y1,
                    fill="#2E7D32" if is_top else "#4C78A8",
                    outline="",
                )
            self.prob_canvas.create_text(
                bar_start_x + PROB_BAR_WIDTH + 8,
                (y0 + y1) / 2,
                text=f"{p * 100:5.1f}%",
                anchor="w",
                font=("Segoe UI", 8, "bold" if is_top else "normal"),
                fill="#1B5E20" if is_top else "#486581",
            )

    def _update_comparison_table(self, results: Optional[Dict[str, Dict]]) -> None:
        for name, lbl in self.cmp_labels.items():
            if not results or results[name]["is_empty"]:
                lbl.configure(text="—", fg="#829AB1")
            else:
                r = results[name]
                lbl.configure(
                    text=f"Số {r['predicted_digit']}  ({r['confidence'] * 100:.1f}%)",
                    fg="#2E7D32" if name == self.selected_model_name else "#1F3A5F",
                )


def main() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    DigitRecognizerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
