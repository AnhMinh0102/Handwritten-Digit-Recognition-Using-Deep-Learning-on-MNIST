# Nhận diện chữ số viết tay MNIST bằng mạng CNN

Dự án sử dụng Python, PyTorch và Torchvision để xây dựng, huấn luyện và đánh giá mô hình CNN trên bộ dữ liệu MNIST, sẵn sàng tích hợp với ứng dụng giao diện người dùng.

## 1. Môi trường lập trình

- **Ngôn ngữ**: Python 3.12.10
- **Môi trường ảo**: `.venv/`
- **Thư viện chính**:
  - `torch 2.5.1+cu124` & `torchvision 0.20.1+cu124` (hỗ trợ GPU CUDA trên RTX 2050, tương thích tốt với Windows Smart App Control)
  - `numpy 2.5.5`
  - `pandas 3.1.2`
  - `matplotlib 3.11.2`
  - `scikit-learn 1.10.0`

### Kích hoạt môi trường ảo (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### Cài đặt lại thư viện phụ thuộc

```powershell
python -m pip install -r requirements.txt
```

## 2. Cấu trúc dự án

```text
NDM/
├── .venv/                  # Môi trường ảo Python
├── data/                   # Dữ liệu dự án
│   ├── raw/                # Dữ liệu MNIST thô tải từ Torchvision
│   └── processed/          # Dữ liệu đã qua tiền xử lý (nếu có)
├── src/                    # Mã nguồn mô hình và xử lý AI
│   ├── __init__.py
│   ├── config.py           # Đường dẫn và cấu hình dùng chung
│   ├── dataset.py          # Tải, tiền xử lý MNIST & tạo DataLoader
│   ├── explore_data.py     # Khám phá, thống kê nhãn & trực quan hóa dữ liệu (Bước 2.1 & 2.2)
│   ├── model.py            # Định nghĩa kiến trúc mạng CNN
│   ├── train.py            # Kịch bản huấn luyện và lưu checkpoint
│   ├── evaluate.py         # Đánh giá (Scikit-learn) & biểu đồ (Matplotlib)
│   └── predict.py          # Module suy luận dùng cho ứng dụng giao diện
├── outputs/                # Kết quả huấn luyện
│   ├── checkpoints/        # Trọng số mô hình đã lưu (.pth)
│   ├── figures/            # Biểu đồ loss, accuracy, confusion matrix...
│   └── logs/               # Nhật ký huấn luyện và báo cáo chỉ số
├── app/                    # Ứng dụng giao diện người dùng
│   ├── __init__.py
│   └── main.py             # Điểm khởi chạy ứng dụng, tích hợp src.predict
├── requirements.txt        # Danh sách thư viện và phiên bản phụ thuộc
├── .gitignore              # Các tệp/thư mục bỏ qua khi dùng Git
└── README.md               # Tài liệu dự án
```

## 3. Kiểm tra nhanh môi trường

```powershell
.\.venv\Scripts\python.exe -c "import torch, torchvision, numpy, pandas, matplotlib, sklearn; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

## 4. Thu thập, khám phá và tiền xử lý dữ liệu (Bước 2.1 & 2.2)

```powershell
.\.venv\Scripts\python.exe -m src.explore_data
```

Kết quả sẽ được lưu tại:
- `data/raw/`: bộ dữ liệu MNIST (60.000 ảnh train, 10.000 ảnh test)
- `data/processed/split_indices.npz`: chỉ số chia Training / Validation (54.000 / 6.000) có phân tầng
- `outputs/logs/mnist_label_distribution.csv`: bảng phân bố nhãn `0–9`
- `outputs/figures/mnist_samples_0_to_9.png`: lưới ảnh chữ số đại diện `0–9`
- `outputs/figures/mnist_label_distribution.png`: biểu đồ cột phân bố nhãn
- `outputs/figures/mnist_preprocessing_check.png`: histogram so sánh pixel trước và sau chuẩn hóa

## 5. Huấn luyện & đánh giá 4 mô hình (Bước 3 & 4)

```powershell
# Huấn luyện cả 4 mô hình: MLP (Baseline), Baseline CNN, Improved CNN, Mini-ResNet + GAP
.\.venv\Scripts\python.exe -m src.train

# Hoặc huấn luyện riêng 1 mô hình (tự gộp vào bảng tổng hợp)
.\.venv\Scripts\python.exe -m src.train --models resnet_gap

# Đánh giá trên tập Test (10.000 ảnh) và xuất toàn bộ biểu đồ báo cáo
.\.venv\Scripts\python.exe -m src.evaluate
```

### Kết quả thực nghiệm trên tập Test (10.000 ảnh)

| Mô hình | Số tham số | Best Val Acc | Test Loss | Test Acc | Macro F1 | Ảnh đoán sai | Thời gian train |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MLP (Baseline) | `235,146` | `97.83%` | `0.0931` | `97.97%` | `0.9795` | `203` | `182.8s` |
| Baseline CNN | `206,922` | `98.78%` | `0.0318` | `98.93%` | `0.9892` | `107` | `262.0s` |
| **Improved CNN** | `871,082` | **`99.50%`** | **`0.0087`** | **`99.68%`** | **`0.9968`** | **`32`** | `380.3s` |
| Mini-ResNet + GAP | **`222,570`** | `99.47%` | `0.0433` | `99.57%` | `0.9957` | `43` | `386.7s` |

*(Ghi chú: `Mini-ResNet + GAP` huấn luyện với `label_smoothing=0.05` và `shear=10°` nên đường loss khi huấn luyện cao hơn mức nền tự nhiên ~`0.28`, đổi lại nhẹ hơn **~3,9×** so với `Improved CNN`.)*

Mô hình tốt nhất (**Improved CNN**) đã được sao chép sẵn tới `outputs/checkpoints/mnist_cnn_best.pth` để tích hợp vào giao diện `app/`.

## 6. Ứng dụng giao diện nhận diện chữ số (Bước 5)

```powershell
# Kiểm tra module suy luận & Grad-CAM qua dòng lệnh
.\.venv\Scripts\python.exe -m src.predict

# Khởi chạy ứng dụng giao diện Desktop (Tkinter)
.\.venv\Scripts\python.exe -m app.main
```

Tính năng của ứng dụng:
- Bảng vẽ chữ số trực tiếp bằng chuột (có nút **Xóa bảng**, chỉnh độ dày nét, tự nhận diện khi nhả chuột).
- Tải ảnh chữ số từ máy (PNG/JPG/BMP/WEBP, tự đảo màu nếu nền sáng và căn giữa về `28×28`).
- Chuyển đổi và so sánh trực tiếp kết quả dự đoán của cả 4 mô hình (`MLP`, `Baseline CNN`, `Improved CNN`, `Mini-ResNet + GAP`).
- Hiển thị ảnh đầu vào `28×28` sau tiền xử lý, **bản đồ nhiệt Grad-CAM**, cảnh báo khi độ tin cậy `< 60%` và biểu đồ phân bố xác suất `0–9`.

## 7. Phiên bản Web & Deploy lên Vercel (ONNX Runtime Web)

Do giao diện Tkinter chỉ chạy Desktop và `torch+cu124` vượt giới hạn bundle Serverless của Vercel, dự án đã cung cấp sẵn phiên bản **Web thuần trình duyệt (không cần backend Python)** trong thư mục `public/`:

```powershell
# Xuất lại 4 mô hình .pth sang public/models/*.onnx (tổng ~5.87 MB)
.\.venv\Scripts\python.exe -m src.export_onnx

# Chạy thử cục bộ phiên bản web
.\.venv\Scripts\python.exe -m http.server 8000 --directory public
```

Cấu hình `vercel.json` đã thiết lập sẵn `outputDirectory: "public"` và bỏ qua bước build Python, nên khi kết nối GitHub repo với Vercel chỉ cần nhấn **Deploy** là chạy ngay.
