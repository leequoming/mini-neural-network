# ĐỀ XUẤT ĐỒ ÁN CUỐI KỲ — PHẦN PHỤ TRÁCH TV1 (MỐC 1)

> **Ghi chú:** Tài liệu này chứa phần nội dung TV1 phụ trách (mô tả bài toán, bảng chức năng và phần thiết kế lõi) để gửi TV3 tổng hợp cùng phần của TV2, TV3 thành file `DeXuat.pdf` (2–3 trang). Nhóm điền bổ sung tên nhóm và MSSV ở bảng thông tin trước khi xuất PDF.

---

## 1. Thông tin đề tài và nhóm thực hiện
- **Tên đề tài:** Xây dựng thư viện mạng nơ-ron gọn nhẹ hướng đối tượng (`mini-neural-network`) bằng Python và NumPy.
- **Môn học:** Phương pháp lập trình hướng đối tượng (Python) — Học kỳ 1, 2026–2027.
- **Nhóm:** Nhóm `XX` *(điền số nhóm trên Moodle)*

| Vai trò | Họ và tên | MSSV | Phạm vi phụ trách chính |
| :--- | :--- | :--- | :--- |
| TV1 | Ngọc Khoa *(điền họ tên đầy đủ)* | *(điền MSSV)* | Lõi mạng: các tầng, hàm loss, gradient, cây exception, tiền xử lý, XOR |
| TV2 | Thái Hà *(điền họ tên đầy đủ)* | *(điền MSSV)* | `Sequential`, optimizer (`SGD`/`Adam`), huấn luyện, callback, đánh giá, Iris |
| TV3 | Lê Quang Minh | *(điền MSSV)* | `Tensor`/autograd, lưu/tải trọng số NPZ & JSON, dữ liệu & MNIST rút gọn |

---

## 2. Mô tả bài toán
Trong học máy hiện đại, các thư viện như PyTorch hay Keras giúp xây dựng và huấn luyện mạng nơ-ron nhanh chóng nhưng ẩn đi cơ chế lan truyền xuôi (*forward pass*), lan truyền ngược (*backward pass*), tính đạo hàm và tối ưu tham số bên trong.

Đồ án nhằm xây dựng một thư viện mạng nơ-ron gọn nhẹ **chỉ sử dụng Python 3.12+ và NumPy** (cùng thư viện chuẩn) theo tư duy lập trình hướng đối tượng rõ ràng, dễ mở rộng và dễ kiểm thử:
- Mô hình hóa từng thành phần của mạng nơ-ron thành các lớp đóng gói độc lập có giao diện thống nhất: tầng xử lý (`Layer`), hàm mất mát (`Loss`), bộ tối ưu (`Optimizer`), mô hình tuần tự (`Sequential`), lịch sử & callback huấn luyện (`History`, `Callback`), cây ngoại lệ riêng (`NeuralNetError`), lưu/tải mô hình và động cơ đạo hàm tự động (`Tensor`).
- Kiểm chứng tính đúng đắn của thuật toán lan truyền ngược bằng kiểm thử sai phân hữu hạn (*finite difference*) và thực nghiệm ngoại tuyến trên 3 bài toán kinh điển: **XOR**, **Iris** và **MNIST rút gọn**.

---

## 3. Bảng chức năng, người phụ trách và tuần dự kiến hoàn thành

| STT | Chức năng đề tài | Mô tả ngắn | Phụ trách | Mốc / Tuần dự kiến |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 5 tầng `forward`/`backward` | Cài đặt `Dense`, `ReLU`, `Sigmoid` (Mốc 1); bổ sung `Softmax`, `Dropout` và kiểm tra gradient sai phân hữu hạn (Mốc 2) | TV1 | Mốc 1 (27/12) → Hoàn thiện Mốc 2 (Tuần cuối / 12/01) |
| 2 | `Sequential` + `MSE` / `CrossEntropy` | Mô hình ghép nối đa hình các tầng (`Sequential`) kết hợp hàm mất mát `MSE` (Mốc 1) và `CrossEntropy` (Mốc 2) | TV1 (`Loss`), TV2 (`Sequential`) | Mốc 1 (27/12) → Hoàn thiện Mốc 2 (12/01) |
| 3 | 2 bộ tối ưu hoán đổi | Xây dựng lớp trừu tượng `Optimizer` với `SGD` (Mốc 1) và `Adam` (Mốc 2), cập nhật tham số tại chỗ | TV2 | Mốc 1 (27/12) → Hoàn thiện Mốc 2 (12/01) |
| 4 | Huấn luyện mini-batch, `History`, `EarlyStopping` | Vòng lặp mini-batch có xáo trộn dữ liệu, theo dõi loss/accuracy tập train & validation, dừng sớm qua `Callback` | TV2 | Mốc 1 (27/12) → Hoàn thiện Mốc 2 (12/01) |
| 5 | Lưu/tải trọng số & cấu hình JSON | Lưu/nạp trọng số định dạng NPZ, kiểm tra cấu hình kiến trúc JSON, kiểm thử round-trip | TV3 | Mốc 2 (12/01) |
| 6 | Autograd (`Tensor`) hỗ trợ `+`, `*`, `@` | Lưu đồ thị tính toán, lan truyền ngược đa nhánh, xử lý broadcasting và kiểm thử đạo hàm | TV3 | Mốc 1 cơ bản (27/12) → Hoàn thiện Mốc 2 (12/01) |
| 7 | Thực nghiệm XOR, Iris, MNIST rút gọn | Tiền xử lý dữ liệu (chuẩn hóa từ tập train, one-hot), cố định seed, chạy ngoại tuyến và báo cáo kết quả | TV1 (XOR), TV2 (Iris), TV3 (MNIST) | Mốc 1 thử XOR → Hoàn thiện cả 3 bộ ở Mốc 2 (12/01) |

---

## 4. Thiết kế lõi mạng (Phần phụ trách TV1)

### 4.1. Cây kế thừa 2 cấp và tính trừu tượng (ABC)
Lõi mạng được thiết kế theo nguyên tắc đóng gói hộp đen và đa hình, tách rõ tầng có trọng số và tầng kích hoạt:

1. **Hệ thống lớp tầng (`src/mini_nn/layers.py`):**
   - **Cấp 0 (ABC):** `Layer(ABC)` định nghĩa thuộc tính đóng gói `_name` (đọc qua `@property name`), 2 phương thức trừu tượng `@abstractmethod` là `forward(X, training=False)` và `backward(grad)`, phương thức mặc định `parameters()` trả về `[]`, hàm tĩnh nội bộ `_validate_2d_array(...)` và `__repr__()`.
   - **Cấp 1 (Lớp trung gian):**
     - `TrainableLayer(Layer)`: kế thừa `Layer`, gọi `super().__init__()`, đánh dấu `parameters()` là `@abstractmethod` để bắt buộc mọi tầng có trọng số phải cài đặt.
     - `ActivationLayer(Layer)`: kế thừa `Layer`, gọi `super().__init__()`, quản lý bộ nhớ đệm `_cache` và phương thức nội bộ `_validate_grad(grad)` kiểm tra thứ tự gọi `forward`/`backward` và khớp kích thước gradient.
   - **Cấp 2 (Lớp cụ thể):**
     - `Dense(TrainableLayer)`: tầng kết nối đầy đủ $Y = XW + b$; kiểm tra bất biến `input_size > 0`, `output_size > 0` và shape qua `@property` (`input_size`, `output_size`, `weights`, `bias`); khởi tạo trọng số tái lập với `seed`.
     - `ReLU(ActivationLayer)` và `Sigmoid(ActivationLayer)`: cài đặt `forward`/`backward` ổn định số học (chặn tràn số `exp` ở `Sigmoid`). *(Mốc 2 sẽ mở rộng thêm `Softmax(ActivationLayer)` và `Dropout(Layer)`.)*

2. **Hệ thống hàm mất mát (`src/mini_nn/losses.py`):**
   - **Lớp gốc (ABC):** `Loss(ABC)` định nghĩa 2 `@abstractmethod` là `forward(y_pred, y_true) -> float` và `backward() -> FloatArray`, cùng helper `_validate_pair(...)` kiểm tra khớp shape/mảng không rỗng.
   - **Lớp cụ thể:** `MSE(Loss)` tính sai số bình phương trung bình `mean((y_pred - y_true) ** 2)` và trả về gradient `2 * (y_pred - y_true) / N`. *(Mốc 2 bổ sung `CrossEntropy(Loss)`.)*

3. **Cây ngoại lệ riêng (`src/mini_nn/errors.py`):**
   - Lớp gốc `NeuralNetError(Exception)` và các lớp con `ShapeMismatchError`, `SerializationError`, `DatasetError` dùng thống nhất toàn dự án.

### 4.2. Quy ước dữ liệu, giao diện và tính đúng của gradient
- **Quy ước shape & kiểu dữ liệu:** Mọi mảng tính toán dùng `np.float64`, mẫu theo hàng: đầu vào $X$ có kích thước $(B, \text{input\_size})$, trọng số $W$ có kích thước $(\text{input\_size}, \text{output\_size})$, độ lệch $b$ có kích thước $(1, \text{output\_size})$, đầu ra $(B, \text{output\_size})$.
- **Không chia gradient trùng:** Hàm mất mát (`MSE`) chịu trách nhiệm chuẩn hóa theo số phần tử; tầng `Dense.backward` tính trực tiếp $dW = X^T \cdot \text{grad}$, $db = \sum \text{grad}$, $dX = \text{grad} \cdot W^T$ mà không chia thêm cho batch size $B$.
- **Tương thích cập nhật tại chỗ:** `Dense.parameters()` trả về tham chiếu trực tiếp tới bộ đệm `(W, dW)` và `(b, db)` để `Optimizer.step(...)` cập nhật tại chỗ mà không cấp phát lại.
- **Kiểm chứng:** Toàn bộ `Dense`, `ReLU`, `Sigmoid`, `MSE` và chuỗi ghép nhiều tầng đều được kiểm thử tự động trong `tests/test_layers.py` và `tests/test_losses.py` bằng đạo hàm sai phân trung tâm ($\varepsilon = 10^{-6}$), đạt `ruff check`, `mypy --strict` và `pytest` 100%.
