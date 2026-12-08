# SkinShift

Repo huấn luyện mô hình cho SkinShift, đề tài phân loại tổn thương da khi đổi từ ảnh soi da (HAM10000) sang ảnh điện thoại (PAD-UFES-20). Ý tưởng và kiến trúc: [`docs/overview/proposal.md`](docs/overview/proposal.md). Cấu trúc thư mục và quy ước: [`AGENTS.md`](AGENTS.md). Cách viết tài liệu, plan, ADR: [`docs/README.md`](docs/README.md). Các bước từ dữ liệu tới triển khai: mục **Pipeline 8 bước** trong [`AGENTS.md`](AGENTS.md#pipeline-8-bước).

Huấn luyện chạy trên Kaggle Notebook với **GPU T4 ×2**.

## Cài đặt

Cần [uv](https://docs.astral.sh/uv/). Chọn bản PyTorch theo máy:

```bash
uv sync --locked --extra cpu     # không có GPU NVIDIA
uv sync --locked --extra cu126   # GPU NVIDIA, driver CUDA 12 (≥ 525)
```

Luôn truyền `--extra` khi chạy `uv sync`. Nếu thiếu, uv gỡ PyTorch khỏi `.venv`.

## Dữ liệu

Dữ liệu không commit vào Git. Ở máy cá nhân, đặt mỗi bộ trong `data/<Dataset>/` và giữ nguyên cấu trúc gốc. Trên Kaggle, gắn qua **Add Input**. Các nguồn dự kiến dùng được liệt kê trong `docs/overview/proposal.md`. Phần lớn chỉ dành cho nghiên cứu, nên kiểm tra điều kiện chia sẻ trước khi tạo Kaggle Dataset riêng.

## Huấn luyện trên Kaggle

1. Push code lên GitHub.
2. Import [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) vào Kaggle. Bật **Internet**, chọn **GPU T4 ×2**, gắn dữ liệu qua **Add Input**.
3. Điền `GIT_REF` (nhánh hoặc tag), `SCRIPT` và `DATA_DIR`. `REPO_URL` đã trỏ sẵn tới repo của nhóm. Repo riêng tư: lưu GitHub token (quyền **Contents: Read-only**) vào **Add-ons → Secrets** rồi điền tên secret vào `GITHUB_SECRET`.
4. Chạy với `SMOKE = True` trước. Khi ổn, đặt `SMOKE = False` và dùng **Save & Run All**.

`NUM_GPUS`: `0` chạy CPU, `1` chạy một GPU, `2` chạy DDP qua `torchrun`. Kết quả ghi vào `/kaggle/working/runs/<script>-<timestamp>/`, với `<script>` là tên file script bỏ đuôi `.py`.

## Quy trình nhóm

- Mỗi người làm trên nhánh riêng, mở PR vào `main`.
- Kết quả đưa vào báo cáo: ghi tag Git và link phiên bản Kaggle Notebook đã lưu.
