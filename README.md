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

## Chạy pipeline

Thứ tự chạy, mỗi bước ghi vào một thư mục mới trong `runs/`. Luôn dùng `uv run --extra cpu` (hoặc `--extra cu126`) để uv không đổi bản PyTorch. Thêm `--smoke` để chạy thử rất nhỏ.

```bash
R=runs; T=$(date -u +%Y%m%dT%H%M%S)
uv run --extra cpu python scripts/prepare_splits.py --data-dir data \
  --output-dir $R/prepare_splits-$T --config configs/prepare_splits.json
uv run --extra cpu python scripts/extract_features.py --data-dir data \
  --samples $R/prepare_splits-$T/samples.csv \
  --output-dir $R/extract_features-$T --config configs/extract_features.json
uv run --extra cpu python scripts/train_domain_shift.py --data-dir $R/extract_features-$T \
  --output-dir $R/train_domain_shift-$T --config configs/train_domain_shift.json --evaluate-test
uv run --extra cpu python scripts/train_clinical.py --data-dir $R/extract_features-$T \
  --e1-run $R/train_domain_shift-$T \
  --output-dir $R/train_clinical-$T --config configs/train_clinical.json --evaluate-test
uv run --extra cpu python scripts/evaluate_conformal.py --data-dir $R/train_domain_shift-$T \
  --output-dir $R/evaluate_conformal-$T --config configs/evaluate_conformal.json --evaluate-test
uv run --extra cpu python scripts/analyze_errors.py --data-dir $R/extract_features-$T \
  --e1-run $R/train_domain_shift-$T --images-dir data \
  --output-dir $R/analyze_errors-$T --config configs/analyze_errors.json --evaluate-test
```

DINOv3 và TabPFN v2.5 là model gated trên Hugging Face: chấp nhận điều khoản trên trang model và đăng nhập bằng `huggingface-cli login` trước khi chạy.

## Chạy toàn bộ pipeline trên Kaggle bằng CLI

`notebooks/kaggle_pipeline.py` chạy cả sáu bước trong một kernel GPU, không cần thao tác trên web. Kernel clone repo tại `GIT_REF`, đọc dữ liệu từ hai Kaggle dataset công khai (`kmader/skin-cancer-mnist-ham10000`, `pssingh1434131/pad-ufes-20`) và đọc weights của model gated từ dataset private `khangdaoz/skinshift-gated-weights` qua biến `SKINSHIFT_MODEL_DIR`.

```bash
# kernel-metadata.json: script kernel, enable_gpu, enable_internet và ba dataset trên.
uv run --extra cpu --with six kaggle kernels push -p <thư-mục-kernel>
uv run --extra cpu --with six kaggle kernels status khangdaoz/skinshift-pipeline
uv run --extra cpu --with six kaggle kernels output khangdaoz/skinshift-pipeline -p runs/kaggle-<tên>
```

Bản `kaggle` trong `uv.lock` thiếu package `six`, nên cần `--with six`.

## Huấn luyện trên Kaggle (notebook)

1. Push code lên GitHub.
2. Import [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) vào Kaggle. Bật **Internet**, chọn **GPU T4 ×2**, gắn dữ liệu qua **Add Input**.
3. Điền `GIT_REF` (nhánh hoặc tag), `SCRIPT`, `DATA_DIR` và `HF_SECRET` (Kaggle Secret chứa Hugging Face token). `REPO_URL` đã trỏ sẵn tới repo của nhóm. Repo riêng tư: lưu GitHub token (quyền **Contents: Read-only**) vào **Add-ons → Secrets** rồi điền tên secret vào `GITHUB_SECRET`.
4. Chạy với `SMOKE = True` trước. Khi ổn, đặt `SMOKE = False` và dùng **Save & Run All**.

`NUM_GPUS`: `0` chạy CPU, `1` chạy một GPU, `2` chạy DDP qua `torchrun`. Kết quả ghi vào `/kaggle/working/runs/<script>-<timestamp>/`, với `<script>` là tên file script bỏ đuôi `.py`.

## Quy trình nhóm

- Mỗi người làm trên nhánh riêng, mở PR vào `main`.
- Kết quả đưa vào báo cáo: ghi tag Git và link phiên bản Kaggle Notebook đã lưu.
