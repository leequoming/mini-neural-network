# ĐỀ XUẤT ĐỒ ÁN CUỐI KỲ — PHẦN PHỤ TRÁCH TV2 (MỐC 1)

> Tài liệu đóng góp của TV2 để TV3 tổng hợp với nội dung của TV1 và TV3 thành `DeXuat.pdf`.

## 1. Thông tin đề tài và phạm vi phụ trách

- **Tên đề tài:** Mini Neural Network Framework.
- **Nhóm:** Nhóm 06.
- **Thành viên:** Phan Thái Hà — TV2 — MSSV: 25122066.
- **Phạm vi:** Mô hình tuần tự, bộ tối ưu, vòng lặp huấn luyện, ghi nhận kết quả, callback, thực nghiệm Iris và tích hợp kiểm thử toàn dự án.

## 2. Mô tả bài toán

Các tầng mạng nơ-ron và hàm mất mát có thể tính toán riêng lẻ nhưng cần một cơ chế điều phối để phối hợp thành mô hình hoàn chỉnh. TV2 phụ trách xây dựng lớp `Sequential` để kết nối các tầng theo thứ tự, thực hiện lan truyền xuôi, lan truyền ngược, thu thập gradient và chuyển chúng cho bộ tối ưu cập nhật trọng số.

Hệ thống cho phép lựa chọn bộ tối ưu, huấn luyện theo mini-batch, xáo trộn dữ liệu có thể tái lập bằng seed, theo dõi loss và accuracy theo từng epoch, đánh giá trên dữ liệu validation và dự kiến bổ sung dừng sớm. Phần lõi chỉ sử dụng Python 3.12 trở lên, NumPy và thư viện chuẩn, không phụ thuộc PyTorch hoặc Keras.

## 3. Bảng chức năng, tiến độ và người phụ trách

| STT | Chức năng | Nội dung thực hiện | Người phụ trách | Tuần/mốc dự kiến |
| :---: | :--- | :--- | :---: | :--- |
| 1 | Mô hình Sequential | Ghép các lớp qua LayerProtocol; forward, backward, parameters, compile, predict, evaluate | TV2 | Mốc 1, 27/12 |
| 2 | Bộ tối ưu | Optimizer (ABC), SGD và Adam; cập nhật trọng số tại chỗ | TV2 | Mốc 1, 27/12; rà soát Mốc 2 |
| 3 | Mini-batch và History | Vòng lặp huấn luyện, shuffle, seed, validation, lưu loss và accuracy theo epoch | TV2 | Mốc 1, 27/12 |
| 4 | Early Stopping | Hoàn thiện Callback và EarlyStopping, theo dõi chỉ số validation, dừng khi không cải thiện | TV2 | Sau Mốc 1; hoàn thành trước Mốc 2, 12/01 |
| 5 | Thực nghiệm Iris | Chia dữ liệu, chuẩn hóa từ tập train, mã hóa nhãn, huấn luyện và đánh giá mô hình | TV2, phối hợp TV1/TV3 | Mốc 2, 12/01 |
| 6 | Tích hợp và kiểm thử | Unit test, README, pyproject.toml, kết quả Ruff, mypy và pytest; bổ sung coverage và test tích hợp | TV2, phối hợp toàn nhóm | Mốc 1 và Mốc 2 |

Ngày 27/12 và 12/01 lấy theo kế hoạch trong đề xuất TV1; nhóm đối chiếu hạn chính thức trên Moodle.

## 4. Thiết kế phần điều phối và huấn luyện

### 4.1. Mô hình tuần tự — model.py

Lớp `Sequential` quản lý danh sách các tầng, hàm mất mát và bộ tối ưu. Đầu vào X là mảng NumPy hai chiều (số mẫu × số đặc trưng), y là mảng nhãn hai chiều (một cột cho phân loại nhị phân hoặc one-hot cho đa lớp).

- `forward(X, training)`: truyền đầu ra của mỗi tầng thành đầu vào của tầng tiếp theo.
- `backward(grad)`: truyền gradient qua các tầng theo thứ tự ngược lại để tính gradient của trọng số.
- `parameters()`: thu thập các cặp (tham số, gradient) từ những tầng có trọng số.
- `compile(optimizer, loss)`: gắn bộ tối ưu và hàm mất mát cho mô hình.
- `fit(X, y, epochs, batch_size, validation_data, seed, shuffle)`: kiểm tra dữ liệu và cấu hình; huấn luyện theo mini-batch; ghi nhận loss, accuracy mỗi epoch; trả về History.
- `predict(X)` và `evaluate(X, y)`: dự đoán ở chế độ suy luận; tính loss và accuracy, không cập nhật trọng số. Phân loại nhị phân dùng ngưỡng 0,5; phân loại đa lớp dùng argmax trên từng hàng.

### 4.2. Bộ tối ưu — optimizer.py

Lớp trừu tượng `Optimizer(ABC)` định nghĩa learning rate và phương thức `step(paras)`. Hai lớp con có thể thay thế nhau mà không thay đổi vòng huấn luyện:

- `SGD`: cập nhật từng tham số theo công thức w ← w − lr × grad.
- `Adam`: duy trì trung bình động bậc nhất (m), bậc hai (v) của gradient cho từng tham số, hiệu chỉnh sai lệch theo số bước t, rồi cập nhật trọng số tại chỗ.

Đây là cách tách thuật toán tối ưu khỏi lớp điều phối mô hình, phù hợp với tính đa hình và mẫu thiết kế Strategy.

### 4.3. Giao diện và lịch sử — protocols.py, history.py

- `LayerProtocol` quy định ba phương thức chung forward, backward, parameters; Sequential làm việc với các đối tượng đáp ứng giao diện mà không cần kiểm tra kiểu từng tầng. Array là bí danh mảng NumPy float64, Parameter là cặp mảng tham số và gradient.
- `EpochResult` sử dụng dataclass frozen=True, chứa epoch, loss, accuracy và hai chỉ số validation tùy chọn. `History` là container lưu các kết quả này; hỗ trợ len, lặp, kiểm tra thành viên, truy cập theo chỉ số và xóa lịch sử.
- Mốc 2 dự kiến bổ sung Callback/EarlyStopping, tích hợp vào fit và kiểm thử điều kiện dừng; xem xét generator và các special method còn thiếu theo checklist chung.

## 5. Kiểm thử và kết quả Mốc 1

| File kiểm thử | Nội dung |
| :--- | :--- |
| `tests/test_model.py` | Shuffle cùng thứ tự giữa X và y, dữ liệu sai shape, fit chưa compile, lịch sử huấn luyện, accuracy đa lớp |
| `tests/test_optimizers.py` | SGD/Adam một bước và nhiều bước, nhiều tham số, gradient thay đổi |
| `tests/test_history.py` | Thêm, truy cập, duyệt, kiểm tra thành viên, biểu diễn và xóa lịch sử |

Kết quả toàn dự án ghi nhận trong KiemTra.txt tại Mốc 1: Ruff không báo lỗi; mypy --strict không báo lỗi ở 10 file nguồn; pytest 37/37 test thành công trên Python 3.12.16. Đây là kết quả kiểm tra phiên bản hiện có, chưa khẳng định hoàn thành toàn bộ yêu cầu Mốc 2 hoặc đã đạt coverage 70%.

## 6. Kế hoạch hoàn thiện Mốc 2

1. Hoàn thiện Callback và EarlyStopping, kiểm thử tích hợp với Sequential.
2. Hoàn thiện các tiêu chí OOP còn thiếu thuộc phần TV2 theo checklist của giảng viên.
3. Huấn luyện và đánh giá trên Iris; ghi nhận loss, accuracy và các kết quả thực nghiệm thực tế.
4. Phối hợp kiểm thử toàn bộ hệ thống, bổ sung fixture, parametrize và mock/fake phù hợp, hướng tới coverage ≥ 70% đo bằng pytest-cov.
5. Cập nhật README, kết quả kiểm thử, rà soát phiên bản Python và nội dung báo cáo cuối kỳ.

## 7. Ghi chú khai báo sử dụng AI

TV2 đã sử dụng ChatGPT/Codex để học khái niệm về Sequential, Adam, History và Protocol; review mã đã viết; hỗ trợ sửa lỗi, docstring, cấu hình kiểm thử và bổ sung trường hợp kiểm thử. Thành viên đã tự đối chiếu mã nguồn, xác nhận nội dung đề xuất và giải thích phần việc của mình khi vấn đáp. Các hỗ trợ khác, bao gồm sơ đồ lớp, cần được nhóm khai báo trung thực trong báo cáo; thiết kế class diagram nộp phải do nhóm tự thực hiện theo quy định của giảng viên.
