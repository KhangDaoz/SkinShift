# AGENTS.md

Quy định chung cho repo, áp dụng cho cả thành viên nhóm và AI coding agent. Hướng dẫn sử dụng nằm trong `README.md`.

## Dự án

Repo huấn luyện mô hình cho SafeScreenAI (xem `docs/overview/idea.md`). Dự án đang ở giai đoạn ý tưởng: chưa chốt task, dataset hay mô hình. Huấn luyện chạy trên Kaggle Notebook (GPU T4 ×2). Máy cá nhân dùng để viết code và chạy thử nhỏ.

## Lệnh

```bash
uv sync --locked --extra cpu   # máy có GPU NVIDIA: --extra cu126
uv run ruff format .
uv run ruff check .
```

## Cấu trúc thư mục

```text
src/safescreenai/      Code dùng chung, import được từ mọi script
  data/                Mỗi dataset một module
  models/              Mỗi họ mô hình một module
  runtime.py           Device, DDP (torchrun), metadata lần chạy
scripts/               Entry point: train_<task>.py, prepare_<dataset>.py
configs/               Siêu tham số: <task>.json
notebooks/             kaggle_train.ipynb: clone repo, chạy một script
tests/                 Unit test cho src/ (tạo khi có code cần test)
docs/                  Tài liệu dự án, quy ước trong docs/README.md
  overview/            Tài liệu chung: đề cương, kiến trúc
  plans/               Kế hoạch công việc
  decisions/           Quyết định kỹ thuật (ADR)
data/<Dataset>/        Dữ liệu gốc, Git bỏ qua
runs/                  Kết quả chạy, Git bỏ qua
```

- Code dùng từ hai script trở lên đưa vào `src/safescreenai/`. Code chỉ một script dùng thì giữ trong script đó.
- Notebook chỉ gọi script, không chứa logic huấn luyện.
- Không hard-code siêu tham số trong script; đặt trong `configs/`.
- Không sửa dữ liệu gốc. Tiền xử lý ghi ra thư mục mới.

## Quy ước script huấn luyện

Notebook Kaggle gọi mọi script theo cùng một cách, nên mỗi `scripts/train_<task>.py` phải:

- Nhận `--data-dir`, `--output-dir`, `--config`, `--device {cpu,cuda}`, `--smoke` (chạy thử rất nhỏ), `--evaluate-test`.
- Chạy được trên CPU, một GPU và `torchrun --nproc-per-node=2`. Dùng `resolve_runtime` và `process_group` trong `runtime.py`.
- Ghi vào `--output-dir` mới: `run.json` (commit, config, môi trường, hash dữ liệu), `metrics.json` và checkpoint tốt nhất. Dưới DDP, chỉ tiến trình chính ghi file.
- Chọn mô hình theo validation. Chỉ dùng test khi có `--evaluate-test`.

## Kaggle

- Kaggle dùng Python và PyTorch có sẵn trong image, không chạy `uv`. Notebook đặt `PYTHONPATH=<repo>/src`.
- Dependency mới phải có trong image Kaggle, hoặc phải thêm `pip install` vào notebook.
- `batch_size` tính theo mỗi tiến trình.

## Quy ước code

- Python 3.12, type hint cho hàm public. Ruff cho format và lint.
- Ưu tiên thư viện chuẩn và PyTorch. Chỉ thêm dependency khi cần.
- Thông báo lỗi trong code viết bằng tiếng Anh. Tài liệu viết bằng tiếng Việt.

## Kiểm tra trước khi báo xong

1. `uv run ruff format .` và `uv run ruff check .` không còn lỗi.
2. Nếu có test trong `tests/`: `uv run pytest` pass.
3. Sửa script huấn luyện: chạy `--smoke --device cpu` tới hết.
4. Code GPU hoặc DDP không kiểm được trên máy không có GPU. Ghi rõ là cần chạy smoke test trên Kaggle với `NUM_GPUS = 2`.

## Git

- Không commit thẳng lên `main`. Tạo nhánh và mở PR.
- Commit message theo [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <mô tả>`. `scope` có thể bỏ.
  - `type`: `feat` (tính năng mới), `fix` (sửa lỗi), `docs` (tài liệu), `refactor` (đổi cấu trúc, không đổi hành vi), `test`, `perf`, `build` (dependency, `pyproject.toml`, `uv.lock`), `ci`, `chore`.
  - Ví dụ: `feat(data): add ViHSD reader`, `docs(decisions): add 0001-chon-dataset-text`, `build: add torch cu126 extra`.
  - Mô tả ngắn, thể mệnh lệnh, không chấm cuối, dòng đầu tối đa 72 ký tự. Mỗi commit chỉ làm một việc.
- **Tuyệt đối không** ghi công AI trong commit hoặc PR: không có `Co-Authored-By: Claude …`, không có `Generated with Claude Code` hay dòng tương tự của bất kỳ AI agent nào.
- Kết quả dùng cho báo cáo phải chạy từ một tag Git.
- Đổi `pyproject.toml` thì chạy `uv lock` và commit cả `uv.lock`.
- Luôn truyền `--extra` cho `uv sync`, vì thiếu extra thì uv gỡ PyTorch.

## Không được làm

- Không commit `data/`, `runs/`, checkpoint, `kaggle.json`, `.env` hoặc token.
- Không đọc hay in nội dung secret.
- Không xóa hay ghi đè file trong `data/` hoặc `runs/`.
