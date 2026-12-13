# SkinShift

Repo huấn luyện mô hình cho SkinShift, đề tài phân loại tổn thương da khi đổi từ ảnh soi da (HAM10000) sang ảnh điện thoại (PAD-UFES-20). Ý tưởng và kiến trúc: [`docs/overview/proposal.md`](docs/overview/proposal.md). Cấu trúc thư mục và quy ước: [`AGENTS.md`](AGENTS.md). Cách viết tài liệu, plan, ADR: [`docs/README.md`](docs/README.md). Các bước từ dữ liệu tới triển khai: mục **Pipeline 8 bước** trong [`AGENTS.md`](AGENTS.md#pipeline-8-bước).

Mọi bước chạy trực tiếp trên máy cá nhân với **GPU RTX 4090 24 GB**.

## Cài đặt

Cần [uv](https://docs.astral.sh/uv/) và GPU NVIDIA có driver CUDA 12 (≥ 525):

```bash
uv sync --locked
```

Môi trường gồm PyTorch và torchvision bản CUDA 12.6, timm, transformers, scikit-learn, XGBoost, TabPFN, umap-learn, pandas và matplotlib. Xem lý do giới hạn phiên bản ở mục Môi trường chạy trong [`AGENTS.md`](AGENTS.md#môi-trường-chạy).

## Dữ liệu

Dữ liệu không commit vào Git. Đặt mỗi bộ trong `data/<Dataset>/` và giữ nguyên cấu trúc gốc. Các nguồn dự kiến dùng được liệt kê trong `docs/overview/proposal.md`. Phần lớn chỉ dành cho nghiên cứu, nên kiểm tra điều kiện chia sẻ trước khi phát tán lại.

## Chạy script

Mọi script trong `scripts/` nhận cùng một bộ tham số (xem [`AGENTS.md`](AGENTS.md#quy-ước-script)). Chạy thử với `--smoke` trước, rồi chạy đầy đủ:

```bash
uv run python scripts/train_TASK.py \
  --data-dir data/<Dataset> \
  --output-dir runs/train_TASK-$(date -u +%Y%m%dT%H%M%SZ) \
  --config configs/TASK.json \
  --device cuda \
  --smoke
```

Kết quả ghi vào `runs/<script>-<timestamp>/`, với `<script>` là tên file script bỏ đuôi `.py`. Thêm `--evaluate-test` khi cần chấm trên tập test.

## Quy trình nhóm

- Mỗi người làm trên nhánh riêng, mở PR vào `main`.
- Kết quả đưa vào báo cáo: ghi tag Git và thư mục `runs/` của lần chạy.
