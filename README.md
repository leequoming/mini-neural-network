# Mini Neural Network Framework

Đề tài 5 — Phương pháp lập trình hướng đối tượng (Python)

Nhóm 06 — HK1 2026–2027

## Thành viên

| Họ tên | MSSV |
|---|---|
| Nguyễn Đình Ngọc Khoa | 25122075 |
| Phan Thái Hà | 25122066 |
| Lê Quang Minh | 25122052 |

## Giới thiệu

Framework mạng nơ-ron thu nhỏ được xây dựng bằng Python và NumPy, hỗ trợ các tầng mạng, forward, backward, hàm mất mát, bộ tối ưu và huấn luyện theo mini-batch.

## Yêu cầu môi trường

- Python 3.12 trở lên (chuẩn kiểm thử: Python 3.12).
- Git.
- uv.

## Cài đặt

```bash
git clone https://github.com/leequoming/mini-neural-network.git
cd mini-neural-network
uv sync --python 3.12
```

## Chạy chương trình

```bash
uv run mini-neural-network
# hoặc
uv run python -m mini_nn
```

## Chạy kiểm thử

```bash
uv run pytest
```

## Kiểm tra chất lượng mã nguồn

```bash
uv run ruff check .
uv run mypy --strict src
uv run pytest
```
