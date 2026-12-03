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
  data/                Đọc và tiền xử lý dữ liệu, mỗi dataset một module
  features/            Tạo và chọn đặc trưng
  models/              Code định nghĩa mô hình, mỗi họ mô hình một module
  evaluation/          Metric, ma trận nhầm lẫn, ROC, phân tích lỗi
  runtime.py           Device, DDP (torchrun), metadata lần chạy
scripts/               Entry point: prepare_<dataset>.py, train_<task>.py, evaluate_<task>.py
configs/               Siêu tham số: <task>.json, mỗi mô hình một file
notebooks/             kaggle_train.ipynb (runner Kaggle), eda_<dataset>.ipynb
app/                   Triển khai: api.py (FastAPI), streamlit_app.py, README.md
reports/figures/       Biểu đồ EDA và đánh giá, có commit
tests/                 Unit test cho src/ (tạo khi có code cần test)
docs/                  Tài liệu dự án, quy ước trong docs/README.md
  overview/            Tài liệu chung: đề cương, kiến trúc
  datasets/            Mô tả từng dataset
  plans/               Kế hoạch công việc
  decisions/           Quyết định kỹ thuật (ADR)
data/<Dataset>/        Dữ liệu gốc, Git bỏ qua
runs/                  Kết quả mọi lần chạy, Git bỏ qua
artifacts/             Model đã chốt để triển khai, Git bỏ qua
Dockerfile             Đóng gói app/ (tạo ở bước 8)
```

Dễ nhầm:

- `src/safescreenai/models/` chứa **code** mô hình. `artifacts/` chứa **file model đã train**.
- `runs/` chứa mọi lần chạy. `artifacts/` chỉ chứa model đã chốt để đưa vào `app/`.

Quy tắc:

- Code dùng từ hai nơi trở lên đưa vào `src/safescreenai/`. Code chỉ một script dùng thì giữ trong script đó.
- Notebook chỉ dùng cho EDA và chạy Kaggle. Logic tái sử dụng đặt trong `src/`.
- Mỗi dataset một notebook EDA. Mỗi notebook chỉ một người sửa tại một thời điểm, vì `.ipynb` merge rất dễ conflict.
- Không hard-code siêu tham số trong script; đặt trong `configs/`.
- Không sửa dữ liệu gốc. Tiền xử lý ghi ra thư mục mới.

## Pipeline 8 bước

| Bước | Code | Output |
| --- | --- | --- |
| 1. Thu thập & hiểu dữ liệu | — | `docs/datasets/<dataset>.md`: nguồn, kích thước, ý nghĩa trường và nhãn |
| 2. EDA | `notebooks/eda_<dataset>.ipynb` | `reports/figures/`, tối thiểu 4 biểu đồ |
| 3. Tiền xử lý | `src/safescreenai/data/`, `scripts/prepare_<dataset>.py` | Dữ liệu đã xử lý ở thư mục mới |
| 4. Feature engineering | `src/safescreenai/features/` | Lý do chọn đặc trưng ghi trong ADR |
| 5. Huấn luyện & tinh chỉnh | `scripts/train_<task>.py`, `configs/` | `runs/<task>-<time>/` |
| 6. Đánh giá | `src/safescreenai/evaluation/`, `scripts/evaluate_<task>.py` | `metrics.json`, `reports/figures/` |
| 7. Đóng gói model | Bước export trong script | `artifacts/<task>/<version>/` |
| 8. Triển khai | `app/`, `Dockerfile` | API `/predict`, demo Streamlit, `app/README.md` |

- **Chống rò rỉ dữ liệu:** scaler, encoder, bộ chọn đặc trưng chỉ fit trên tập train, rồi áp dụng cho validation và test.
- **Huấn luyện:** so sánh tối thiểu 2 mô hình, mỗi mô hình một config. Tìm siêu tham số bằng GridSearch, RandomSearch hoặc Optuna; khai báo không gian tìm kiếm trong config.
- **Đánh giá:** báo cáo nhiều chỉ số, có ma trận nhầm lẫn và ROC nếu là bài toán phân lớp. Phân tích vài ca sai điển hình.
- **Artifact:** mỗi version một thư mục, gồm file model (`.pt` hoặc `.joblib`) và `model.json` ghi version model, Git commit, hash dữ liệu, metric.
- **Triển khai:** `app/` chỉ load model từ `artifacts/`, không import code huấn luyện. `/predict` trả JSON. Sơ đồ kiến trúc đặt trong `docs/overview/`.

## Quy ước script huấn luyện

Notebook Kaggle gọi mọi script theo cùng một cách, nên mỗi `scripts/train_<task>.py` phải:

- Nhận `--data-dir`, `--output-dir`, `--config`, `--device {cpu,cuda}`, `--smoke` (chạy thử rất nhỏ), `--evaluate-test`.
- Mô hình PyTorch: chạy được trên CPU, một GPU và `torchrun --nproc-per-node=2`. Dùng `resolve_runtime` và `process_group` trong `runtime.py`. Mô hình sklearn không cần DDP, lưu bằng `joblib`.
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

- Không commit `data/`, `runs/`, `artifacts/`, checkpoint, `kaggle.json`, `.env` hoặc token.
- Không đọc hay in nội dung secret.
- Không xóa hay ghi đè file trong `data/`, `runs/` hoặc `artifacts/`.
