# SkinShift

Repo huấn luyện mô hình cho SkinShift, đề tài phân loại tổn thương da khi đổi từ ảnh soi da (HAM10000) sang ảnh điện thoại (PAD-UFES-20). Ý tưởng và kiến trúc: [`docs/overview/proposal.md`](docs/overview/proposal.md). Cấu trúc thư mục và quy ước: [`AGENTS.md`](AGENTS.md). Cách viết tài liệu, plan, ADR: [`docs/README.md`](docs/README.md). Các bước từ dữ liệu tới triển khai: mục **Pipeline 8 bước** trong [`AGENTS.md`](AGENTS.md#pipeline-8-bước).

Huấn luyện chạy trên Kaggle Notebook với **GPU T4 ×2**.

## Cài đặt

Cần [uv](https://docs.astral.sh/uv/). Chọn bản PyTorch theo máy:

```bash
uv sync --locked --extra cpu     # không có GPU NVIDIA
uv sync --locked --extra cu126   # GPU NVIDIA, driver CUDA 12 (≥ 525)
```

Luôn truyền `--extra` khi chạy `uv sync` và `uv run`, ví dụ `uv run --extra cpu pytest`. Nếu thiếu, uv gỡ PyTorch hoặc cài bản CUDA từ PyPI.

## Dữ liệu

Dữ liệu không commit vào Git. Ở máy cá nhân, đặt mỗi bộ trong `data/<Dataset>/` và giữ nguyên cấu trúc gốc. Trên Kaggle, gắn qua **Add Input**. Các nguồn dự kiến dùng được liệt kê trong `docs/overview/proposal.md`. Phần lớn chỉ dành cho nghiên cứu, nên kiểm tra điều kiện chia sẻ trước khi tạo Kaggle Dataset riêng.

## Huấn luyện trên Kaggle

1. Push code lên GitHub.
2. Import [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) vào Kaggle. Bật **Internet**, chọn **GPU T4 ×2**, gắn dữ liệu qua **Add Input**.
3. Điền `GIT_REF` (nhánh hoặc tag), `SCRIPT` và `DATA_DIR`. `REPO_URL` đã trỏ sẵn tới repo của nhóm. Repo riêng tư: lưu GitHub token (quyền **Contents: Read-only**) vào **Add-ons → Secrets** rồi điền tên secret vào `GITHUB_SECRET`.
4. Chạy với `SMOKE = True` trước. Khi ổn, đặt `SMOKE = False` và dùng **Save & Run All**.

`NUM_GPUS`: `0` chạy CPU, `1` chạy một GPU, `2` chạy DDP qua `torchrun`. Kết quả ghi vào `/kaggle/working/runs/<script>-<timestamp>/`, với `<script>` là tên file script bỏ đuôi `.py`.

## Chạy toàn bộ pipeline bằng chuỗi kernel

`kaggle/run_chain.py` sinh một kernel Kaggle cho mỗi bước trong `kaggle/build/<slug>/`, push theo thứ tự phụ thuộc và tải output của mỗi kernel về `runs/kaggle-<slug>-v<version>/`. Sơ đồ kernel nằm trong [plan chạy toàn bộ pipeline](docs/plans/2026-12-13-chay-toan-bo-pipeline.md).

```bash
# Chạy thử rất nhỏ trên Kaggle, từ đầu nhánh đã push
uv run --extra cpu --with six python kaggle/run_chain.py --git-ref <nhánh> --smoke
# Lần chạy cho báo cáo, từ một tag
uv run --extra cpu --with six python kaggle/run_chain.py --git-ref <tag>
# Chỉ chạy lại vài kernel; các kernel khác coi như đã xong
uv run --extra cpu --with six python kaggle/run_chain.py --git-ref <tag> --only K1 P3
```

Mỗi lần chạy ghi `runs/kaggle-chain-<thời gian>.json` với slug, version và trạng thái từng kernel. Dữ liệu và trọng số gắn vào kernel: `kmader/skin-cancer-mnist-ham10000`, `mahdavi1202/skin-cancer` và `khangdaoz/skinshift-gated-weights` (DINOv3, Derm Foundation, TabPFN 2.5).

Chạy một script trên máy cá nhân, ví dụ bước chia tập:

```bash
uv run --extra cpu python scripts/prepare_splits.py --data-dir data --output-dir runs/prepare_splits-local \
  --config configs/prepare_splits.json --smoke
```

Script đọc output của bước trước qua `--inputs <thư mục run> ...`.

## Quy trình nhóm

- Mỗi người làm trên nhánh riêng, mở PR vào `main`.
- Kết quả đưa vào báo cáo: ghi tag Git và link phiên bản Kaggle Notebook đã lưu.
