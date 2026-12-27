# ĐỀ XUẤT ĐỒ ÁN: MINI NEURAL NETWORK

---

## 1. Thông tin chung

- **Tên đề tài:** Xây dựng thư viện mạng nơ-ron gọn nhẹ (_Mini Neural Network_) bằng Python hướng đối tượng và NumPy
- **Mã nhóm:** `Nhom[XX]`
- **Học phần / Lớp:** `CSC10003 - 25TNT2`
- **Kho lưu trữ Git:** `https://github.com/leequoming/mini-neural-network` (tag Mốc 1: `moc1`, tag Mốc 2: `moc2`)

| Vai trò | Họ và tên                          | MSSV          | Phạm vi phụ trách chính                                                                              | Trách nhiệm phối hợp                                                                        |
| :------ | :--------------------------------- | :------------ | :--------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------ |
| **TV1** | `[ĐIỀN họ tên đầy đủ — Ngọc Khoa]` | `[ĐIỀN MSSV]` | Lõi mạng: các tầng (Layer), hàm mất mát (Loss), tính gradient, tiền xử lý dữ liệu; thực nghiệm XOR   | Kiểm tra tính toán, bất biến lớp, cây kế thừa 2 cấp và lỗi đầu vào                          |
| **TV2** | `[ĐIỀN họ tên đầy đủ — Thái Hà]`   | `[ĐIỀN MSSV]` | `Sequential`, `Optimizer`, vòng lặp huấn luyện, `Callback`, `History`, đánh giá; thực nghiệm Iris    | Tích hợp hệ thống; điều phối cấu trúc package, `ruff`, `mypy --strict`, `pytest` & coverage |
| **TV3** | Lê Quang Minh                      | `25122052`    | `Tensor` / Autograd (`+`, `*`, `@`), lưu/tải trọng số NPZ & cấu hình JSON; thực nghiệm MNIST rút gọn | Quản lý dữ liệu mẫu ngoại tuyến, tổng hợp tài liệu UML do cả nhóm tự vẽ, đóng gói hồ sơ     |

---

## 2. Mô tả bài toán và mục tiêu

_(TV1 rà soát và bổ sung chi tiết thiết kế lõi nếu nhóm có điều chỉnh)_

### 2.1. Đặt vấn đề và mục tiêu

Các thư viện học sâu phổ biến (như PyTorch, TensorFlow/Keras) đóng gói sâu cơ chế lan truyền xuôi, lan truyền ngược và tối ưu hóa, khiến người học khó nắm rõ kiến trúc hướng đối tượng và bản chất toán học bên dưới. Đề tài xây dựng một thư viện mạng nơ-ron truyền thẳng gọn nhẹ (`mini_nn`) từ đầu trên **Python 3.12+**, tuân thủ các nguyên tắc thiết kế hướng đối tượng (OOP, SOLID) và kiểm thử tự động:

- **Ràng buộc công nghệ:** Phần lõi chỉ sử dụng **NumPy** (`np.float64` nhất quán) và thư viện chuẩn Python; không sử dụng PyTorch, TensorFlow hay LangChain cho lõi. `matplotlib` chỉ dùng để trực quan hóa kết quả; `scikit-learn` chỉ được phép dùng để đối chiếu trong kiểm thử.
- **Yêu cầu thiết kế:** Tối thiểu 8 lớp tự viết (không tính lớp kiểm thử và ngoại lệ), đáp ứng đầy đủ 7 chức năng đề tài và 12 tiêu chí kỹ thuật (package chuẩn, đóng gói hộp đen, UML đủ 6 loại quan hệ có bội số, `@classmethod`/`@property`/`@dataclass(frozen=True)`, toán tử & container/generator, cây kế thừa 2 cấp, `ABC` & `typing.Protocol`, mixin, ngoại lệ riêng & context manager, `pytest` đạt coverage ≥ 70%, ít nhất 2 mẫu thiết kế).
- **Quy ước dữ liệu và tính toán lõi:**
  - Mẫu tổ chức theo hàng: đầu vào `X (B, input_size)`, trọng số `W (input_size, output_size)`, bias `b (1, output_size)`, đầu ra `(B, output_size)`; gradient cùng shape với biến.
  - Giao diện thống nhất: tầng triển khai `forward(X, training)`, `backward(grad)`, `parameters()`; hàm mất mát triển khai `forward(y_pred, y_true)`, `backward()` (tự chịu trách nhiệm chuẩn hóa theo định nghĩa loss, không chia batch lặp ở tầng `Dense`).
  - Engine `Tensor`/Autograd được thiết kế độc lập với cơ chế backward thủ công của mạng tầng (đáp ứng song song cả hai yêu cầu đề tài).

### 2.2. Đề xuất phương án quản lý dữ liệu mẫu (TV3 đề xuất)

Để bảo đảm tính tái lập (_reproducibility_) và chạy kiểm thử hoàn toàn ngoại tuyến (_offline_):

- Toàn bộ bộ dữ liệu mẫu gọn nhẹ (XOR tạo bằng công thức/seed cố định, Iris và MNIST rút gọn trích xuất mẫu nhỏ định dạng `.npz`/`.csv`) được lưu trực tiếp trong thư mục `data/`, **không** tải dữ liệu tự động từ Internet và không dùng API key trong quá trình chạy `pytest`.
- Tách biệt rõ các tập `train / validation / test` trước khi chuẩn hóa; các tham số chuẩn hóa (mean/std hoặc min/max) chỉ tính trên tập `train` và áp dụng cho `validation`/`test` để tránh rò rỉ dữ liệu (_data leakage_).
- Mọi thao tác khởi tạo trọng số, xáo trộn mini-batch và dropout đều hỗ trợ truyền `seed` cố định (`np.random.default_rng(seed)`).

---

## 3. Bảng chức năng, phân công và tiến độ dự kiến

> **Mốc chấm điểm chính thức:**
>
> - **Mốc 1 (40%, hạn 27/12):** Thiết kế hệ thống, các lớp lõi, `ABC`, `Protocol`, unit test đầu tiên, `DeXuat.pdf` và `ClassDiagram`.
> - **Mốc 2 (60%, hạn 12/01):** Hoàn thiện 7/7 chức năng, đủ 12 tiêu chí kỹ thuật, coverage ≥ 70%, 3 thực nghiệm, báo cáo, slide demo và vấn đáp.

| STT | Nhóm chức năng / Hạng mục                                    | Mô tả cụ thể                                                                                                                                                                                                                                                           |        Phụ trách        |    Mốc    |             Tuần dự kiến              |
| :-: | :----------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------: | :-------: | :-----------------------------------: |
|  1  | **Các tầng mạng (`layers.py`)**                              | Mốc 1: `ABC` lớp tầng, cây kế thừa 2 cấp, `Dense`, `ReLU`, `Sigmoid` (`forward`/`backward`, kiểm tra bất biến). Mốc 2: bổ sung `Softmax` (ổn định số học trừ max), `Dropout` (mask nhất quán lúc train/eval).                                                          |           TV1           | Mốc 1 → 2 | `[Tuần X]` (trước 27/12) → `[Tuần Y]` |
|  2  | **Hàm mất mát & Ngoại lệ (`losses.py`, `errors.py`)**        | Mốc 1: giao diện `Loss`, `MSE`, cây ngoại lệ gốc `NeuralNetError` và các lớp con (`ShapeMismatchError`, `SerializationError`, `DatasetError`). Mốc 2: bổ sung `CrossEntropy` (tránh `log(0)`), kiểm tra gradient bằng sai phân hữu hạn.                                |           TV1           | Mốc 1 → 2 | `[Tuần X]` (trước 27/12) → `[Tuần Y]` |
|  3  | **Mô hình `Sequential` & Giao diện `Protocol` (`model.py`)** | Mốc 1: ghép chuỗi tầng đa hình qua `Protocol`, `compile`, `forward`/`backward`, vòng lặp mini-batch, tính loss/accuracy. Mốc 2: `validation_data`, `predict`/`evaluate`, tích hợp kiểm thử toàn repo.                                                                  |           TV2           | Mốc 1 → 2 | `[Tuần X]` (trước 27/12) → `[Tuần Y]` |
|  4  | **Bộ tối ưu hóa (`optimizer.py`)**                           | Mốc 1: `Optimizer` (`ABC`) và `SGD` cập nhật tham số tại chỗ. Mốc 2: hoàn thiện `Adam`, thống nhất giao diện để hoán đổi linh hoạt (mẫu **Strategy**).                                                                                                                 |           TV2           | Mốc 1 → 2 | `[Tuần X]` (trước 27/12) → `[Tuần Y]` |
|  5  | **Lịch sử & Callback (`history.py`, `callback.py`)**         | `@dataclass(frozen=True)` `EpochResult`, container `History` (`__len__`, `__iter__`, `__contains__`), generator nếu phù hợp, `Callback` và `EarlyStopping` (kèm mock/fake trong `pytest`).                                                                             |           TV2           | Mốc 1 → 2 |        `[Tuần X]` → `[Tuần Y]`        |
|  6  | **Tensor & Autograd (`tensor.py`)**                          | Lớp `Tensor` bọc `np.float64`, lưu đồ thị tính toán DAG, hỗ trợ toán tử `+`, `-`, `*`, `**`, `@`, `sum`, `mean`, `relu`, `backward()` theo thứ tự topo, giảm chiều gradient sau broadcasting, defensive copy, `@classmethod` tạo thay thế và context manager `NoGrad`. |           TV3           | Mốc 1 → 2 | `[Tuần X]` (trước 27/12) → `[Tuần Y]` |
|  7  | **Lưu/tải trọng số & Cấu hình JSON (`serialization.py`)**    | Lưu và tải trọng số định dạng `.npz`, đọc/ghi và kiểm tra hợp lệ kiến trúc mạng từ JSON, xây dựng model từ cấu hình (mẫu **Factory**), kiểm thử _round-trip_ cho dự đoán tương đương; áp dụng **Mixin** dùng chung cho ≥ 2 lớp.                                        |           TV3           |   Mốc 2   | `[Tuần Y]` (sau 27/12 – trước 12/01)  |
|  8  | **Tiền xử lý, Dữ liệu mẫu & 3 Thực nghiệm**                  | Chuẩn hóa/one-hot (`preprocessing.py`) & bài toán **XOR** (TV1); bài toán **Iris** (TV2); quản lý dữ liệu mẫu ngoại tuyến (`datasets.py`) & **MNIST rút gọn** (TV3).                                                                                                   |      TV1, TV2, TV3      |   Mốc 2   |     `[Tuần Z]` (trước tuần cuối)      |
|  9  | **Cấu hình dự án, Kiểm thử & Chất lượng mã**                 | Cấu hình `pyproject.toml`, entry point `__main__.py`, `README.md`, đảm bảo `ruff check .`, `mypy --strict src`, `pytest` (fixture, parametrize, raises, mock/fake) đạt coverage ≥ 70% và xuất `KiemTra.txt`.                                                           | TV2 (chủ trì), cả nhóm  | Mốc 1 & 2 |    Xuyên suốt (`27/12` & `12/01`)     |
| 10  | **Sơ đồ lớp UML, Báo cáo & Đóng gói**                        | Cả nhóm tự thiết kế và vẽ `ClassDiagram` (đủ 6 quan hệ + bội số, khớp code tại `moc1` và cập nhật tại `moc2`); hoàn thiện `DeXuat.pdf`, `Checklist.pdf`, `BaoCao.pdf`, `Slides.pdf`, `Repo.txt`, gắn tag và nén ZIP đúng chuẩn.                                        | TV3 (tổng hợp), cả nhóm | Mốc 1 & 2 |   `27/12` (Mốc 1) & `12/01` (Mốc 2)   |

---

## 4. Cấu trúc thư mục dự kiến và tiêu chí nghiệm thu

```text
mini-neural-network/
├── pyproject.toml          # Cấu hình package, ruff, mypy --strict, pytest
├── README.md               # Thành viên, hướng dẫn cài đặt và chạy demo
├── docs/                   # Đề xuất, ClassDiagram (.png + nguồn), báo cáo, checklist
├── data/                   # Dữ liệu mẫu ngoại tuyến kích thước nhỏ (Iris, MNIST rút gọn)
├── src/mini_nn/            # Mã nguồn chính (errors, layers, losses, model, optimizer,
│                           # history, callback, tensor, serialization, preprocessing, datasets)
└── tests/                  # Unit test & integration test chạy hoàn toàn ngoại tuyến
```

**Tiêu chí nghiệm thu Mốc 1 (27/12):**

1. Bộ 3 lệnh kiểm tra `ruff check .`, `mypy --strict src`, và `pytest` chạy đạt không lỗi trên đúng commit gắn tag `moc1`.
2. Hồ sơ nộp `Nhom[XX]_Moc1.zip` đầy đủ: `DeXuat.pdf` (2–3 trang), `ClassDiagram.png` + file nguồn do nhóm tự vẽ (đủ 6 loại quan hệ và bội số, khớp mã nguồn), `src/`, `tests/`, `pyproject.toml`, `README.md`, `KiemTra.txt`, `Repo.txt`.
