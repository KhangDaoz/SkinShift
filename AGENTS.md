# AGENTS.md

Quy định chung cho repo, áp dụng cho cả thành viên nhóm và AI coding agent. Hướng dẫn sử dụng nằm trong `README.md`.

## Dự án

Repo huấn luyện mô hình cho SkinShift (xem `docs/overview/proposal.md`). Đề tài: phân loại tổn thương da khi đổi từ ảnh soi da (HAM10000) sang ảnh điện thoại (PAD-UFES-20). Huấn luyện chạy trên Kaggle Notebook (GPU T4 ×2). Máy cá nhân dùng để viết code và chạy thử nhỏ.

## Yêu cầu của giảng viên

Bài tập lớn phải đáp ứng các yêu cầu sau. Khi thêm hoặc bỏ một phần của đề tài, kiểm tra lại các yêu cầu này.

- Dữ liệu tự tìm kiếm, tối thiểu 2 bộ dữ liệu.
- Phương pháp tổng hợp những kiến thức đã học (bài giảng trong `docs/slides/`).
- Phân tích kết quả và lỗi của mô hình.
- Điểm cộng: bổ sung kiến thức nằm ngoài phần được dạy, mới nhất về ML.

Báo cáo nộp là `reports/main-en.tex`. `reports/main-vi.tex` là bản đọc nhanh, giữ cùng cấu trúc với bản tiếng Anh.

## Lệnh

```bash
uv sync --locked --extra cpu   # máy có GPU NVIDIA: --extra cu126
uv run --extra cpu ruff format .
uv run --extra cpu ruff check .
uv run --extra cpu pytest
```

Luôn truyền `--extra` cho `uv run`. `tabpfn` và `timm` phụ thuộc PyTorch, nên thiếu extra thì uv cài bản PyTorch CUDA từ PyPI.

## Cấu trúc thư mục

```text
src/skinshift/         Code dùng chung, import được từ mọi script
  data/                Đọc và tiền xử lý dữ liệu, mỗi dataset một module
  features/            Tạo và chọn đặc trưng
  models/              Code định nghĩa mô hình, mỗi họ mô hình một module
  evaluation/          Đánh giá mô hình
  runtime.py           Device, DDP (torchrun), metadata lần chạy
scripts/               Entry point: <việc>_<task>.py (prepare_, extract_, train_, evaluate_, ...)
configs/               Siêu tham số: <task>.json
notebooks/             kaggle_train.ipynb (runner Kaggle), eda_<dataset>.ipynb
app/                   Triển khai: API, demo, hướng dẫn
reports/               Báo cáo LaTeX: main-vi.tex, main-en.tex, references.bib
  figures/             Biểu đồ EDA và đánh giá, có commit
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

- `src/skinshift/models/` chứa **code** mô hình. `artifacts/` chứa **file model đã train**.
- `runs/` chứa mọi lần chạy. `artifacts/` chỉ chứa model đã chốt để đưa vào `app/`.

Quy tắc:

- Code dùng từ hai nơi trở lên đưa vào `src/skinshift/`. Code chỉ một script dùng thì giữ trong script đó.
- Notebook chỉ dùng cho EDA và chạy Kaggle. Logic tái sử dụng đặt trong `src/`.
- Mỗi dataset một notebook EDA. Mỗi notebook chỉ một người sửa tại một thời điểm, vì `.ipynb` merge rất dễ conflict.
- Không hard-code siêu tham số trong script; đặt trong `configs/`.
- Không sửa dữ liệu gốc. Tiền xử lý ghi ra thư mục mới.

## Pipeline 8 bước

| Bước | Code | Output |
| --- | --- | --- |
| 1. Thu thập & hiểu dữ liệu | — | `docs/datasets/<dataset>.md`: nguồn, kích thước, ý nghĩa trường và nhãn |
| 2. EDA | `notebooks/eda_<dataset>.ipynb` | `reports/figures/` |
| 3. Tiền xử lý | `src/skinshift/data/`, `scripts/prepare_<dataset>.py` | Dữ liệu đã xử lý ở thư mục mới |
| 4. Feature engineering | `src/skinshift/features/` | Lý do chọn đặc trưng ghi trong ADR |
| 5. Huấn luyện & tinh chỉnh | `scripts/train_<task>.py`, `configs/` | `runs/<script>-<time>/` |
| 6. Đánh giá | `src/skinshift/evaluation/`, `scripts/evaluate_<task>.py` | `metrics.json`, `reports/figures/` |
| 7. Đóng gói model | Bước export trong script | `artifacts/<task>/<version>/` |
| 8. Triển khai | `app/`, `Dockerfile` | API, demo, hướng dẫn triển khai |

- **Chống rò rỉ dữ liệu:** bước nào học từ dữ liệu thì chỉ fit trên tập train, rồi áp dụng cho validation và test.
- **Huấn luyện:** mỗi mô hình và cấu hình được so sánh có config riêng trong `configs/`.
- **Đánh giá:** dùng các chỉ số phù hợp bài toán, kèm phân tích lỗi.
- **Artifact:** mỗi version một thư mục, kèm metadata đủ để truy lại code, dữ liệu và kết quả đánh giá.
- **Triển khai:** `app/` chỉ load model từ `artifacts/`, không import code huấn luyện. Sơ đồ kiến trúc đặt trong `docs/overview/`.

## Quy ước script

Notebook Kaggle gọi mọi script trong `scripts/` theo cùng một cách. Tên script: `<việc>_<task>.py`, ví dụ `prepare_`, `extract_`, `train_`, `evaluate_`.

Mọi script:

- Nhận `--data-dir`, `--output-dir`, `--config`, `--device {cpu,cuda}`, `--smoke` (chạy thử rất nhỏ). Script không dùng PyTorch vẫn nhận `--device` và bỏ qua.
- Ghi vào `--output-dir` mới: `run.json` (commit, config, môi trường, hash dữ liệu) và kết quả của script.

Script dùng PyTorch:

- Chạy được trên CPU, một GPU và `torchrun --nproc-per-node=2`. Dùng `resolve_runtime` và `process_group` trong `runtime.py`.
- Dưới DDP, chỉ tiến trình chính ghi file.

Script chọn hoặc đánh giá mô hình:

- Nhận thêm `--evaluate-test`. Ghi `metrics.json` và mô hình tốt nhất (checkpoint hoặc file model).
- Chọn mô hình theo validation hoặc cross-validation trên tập train. Chỉ dùng test khi có `--evaluate-test`.

## Tái lập kết quả

Mọi kết quả phải chạy lại được từ những gì đã lưu, theo ML Reproducibility Checklist của NeurIPS (Pineau et al., 2021).

- Seed lấy từ config, áp dụng cho mọi bước ngẫu nhiên, và ghi vào `run.json`.
- `run.json` ghi thêm lệnh chạy, phiên bản thư viện, GPU, và slug, version của kernel Kaggle cùng các input.
- Mỗi lần chạy ghi `log.txt`, `metrics.json` kèm khoảng tin cậy, và dự đoán từng mẫu.
- Hình sinh bằng code từ file kết quả. Không sửa tay số liệu hay hình.

## Kaggle

Toàn bộ huấn luyện chạy trên Kaggle Notebook và được điều khiển bằng Kaggle CLI từ máy cá nhân. Pipeline được chia thành nhiều kernel chạy song song theo phụ thuộc dữ liệu: trích đặc trưng ảnh một lần, chạy E1 song song cho từng backbone, rồi chạy song song E2, E3 và phân tích lỗi. Trong mỗi kernel, các bộ phân loại của scikit-learn chạy song song trên CPU, còn XGBoost và TabPFN chạy trên GPU T4.

Cách dùng Kaggle CLI:

- Gọi CLI qua `uv run --extra cpu --with six kaggle ...`, vì gói `kaggle` trong lock thiếu `six`.
- Mỗi kernel là một thư mục có `kernel-metadata.json`: `dataset_sources` gắn dữ liệu và trọng số, `kernel_sources` gắn output của kernel trước làm input, `enable_gpu` bật GPU.
- `kaggle kernels push -p <thư mục>` chạy kernel, `kaggle kernels status <user>/<slug>` xem trạng thái, `kaggle kernels output <user>/<slug> -p <thư mục mới>` tải kết quả về.
- Kernel tiếp theo chỉ push khi các kernel nó phụ thuộc đã xong.

Môi trường trong kernel:

- Kaggle dùng Python và PyTorch có sẵn trong image, không chạy `uv`. Notebook đặt `PYTHONPATH=<repo>/src`.
- Dependency mới phải có trong image Kaggle, hoặc phải thêm `pip install` vào notebook.
- `batch_size` tính theo mỗi tiến trình.

## Quy ước code

- Python 3.12, type hint cho hàm public. Ruff cho format và lint.
- Ưu tiên thư viện chuẩn và PyTorch. Chỉ thêm dependency khi cần.
- Thông báo lỗi trong code viết bằng tiếng Anh. Tài liệu viết bằng tiếng Việt.

## Báo cáo

- Giữ cùng cấu trúc và nội dung giữa `reports/main-vi.tex` và `reports/main-en.tex`. Dùng chung `reports/references.bib`.
- Ưu tiên mẫu của giảng viên. Giữ định dạng thống nhất bằng preamble LaTeX và dùng tiêu đề ngắn, rõ nội dung.
- Viết câu rõ chủ ngữ, đi thẳng vào phương pháp, số liệu hoặc nhận định có căn cứ. Bỏ lời dẫn chung chung, nhận xét phóng đại và câu lặp ý. Giữ thuật ngữ nhất quán và giải thích chữ viết tắt ở lần đầu.
- **Viết hoa.** Trong đề mục và chú thích, viết hoa chữ đầu như câu văn. Giữ nguyên tên riêng, tên mô hình, tên bộ dữ liệu và chữ viết tắt. Chữ in hoa ở bìa và đầu chương do định dạng LaTeX quy định.
- **Dấu câu.** Đặt dấu sát chữ đứng trước và cách chữ đứng sau một khoảng trắng. Không chèn khoảng trắng sát phía trong ngoặc. Dùng dấu chấm cuối câu hoàn chỉnh và bỏ dấu chấm, dấu hai chấm ở cuối đề mục. Đặt trích dẫn trước dấu chấm câu, dùng `~\cite{...}` trong LaTeX.
- **Dấu chấm phẩy.** Ưu tiên dấu chấm giữa hai câu độc lập. Chỉ dùng dấu chấm phẩy để phân tách các vế song song có cấu trúc dài hoặc các mục liệt kê đã chứa dấu phẩy. Ví dụ `Các trường dùng chung gồm tuổi, giới và vị trí tổn thương; các trường riêng của PAD-UFES-20 gồm ngứa, chảy máu và đường kính.`
- **Dấu chấm với ngoặc đơn.** Nếu phần trong ngoặc thuộc câu đang viết, đặt dấu chấm sau ngoặc đóng, như `Nhóm đánh giá năm lớp (xem Bảng 3.1).` Nếu cả câu đứng riêng trong ngoặc, đặt dấu chấm trước ngoặc đóng, như `(Bảng đầy đủ nằm ở Phụ lục A.)`
- **In đậm và in nghiêng.** Để LaTeX định dạng bìa và đề mục. Trong thân bài, dùng chữ đứng, không đậm cho văn bản và tên mô hình. In nghiêng thuật ngữ tiếng Anh khi giới thiệu kèm bản dịch lần đầu. Viết biến bằng chế độ toán và dùng `\texttt{}` cho tên tệp, lệnh và nhãn gốc.
- Đặt chú thích trên bảng, dưới hình và dẫn chiếu trong văn bản. Trích nguồn cho mọi nội dung lấy từ tài liệu khác.
- Nêu nguồn và độ tin cậy của nhãn, luồng chọn mẫu, cách chia tập, khoảng tin cậy, hiệu năng theo nhóm con, lỗi và nơi lấy mã nguồn, dữ liệu.
- Lấy số liệu từ `metrics.json` của lần chạy có tag Git. Nêu đóng góp, hạn chế và hướng phát triển trong kết luận.
- Biên dịch hai bản trong `reports/` bằng `latexmk -xelatex main-vi.tex main-en.tex` (cần `biber`).

## Kiểm tra trước khi báo xong

1. `uv run --extra cpu ruff format .` và `uv run --extra cpu ruff check .` không còn lỗi.
2. Nếu có test trong `tests/`: `uv run --extra cpu pytest` pass.
3. Sửa script trong `scripts/`: chạy `--smoke --device cpu` tới hết.
4. Code GPU hoặc DDP không kiểm được trên máy không có GPU. Ghi rõ là cần chạy smoke test trên Kaggle với `NUM_GPUS = 2`.

## Git

- Không commit thẳng lên `main`. Tạo nhánh và mở PR.
- Commit message theo [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <mô tả>`. `scope` có thể bỏ.
  - `type`: `feat` (tính năng mới), `fix` (sửa lỗi), `docs` (tài liệu), `refactor` (đổi cấu trúc, không đổi hành vi), `test`, `perf`, `build` (dependency, `pyproject.toml`, `uv.lock`), `ci`, `chore`.
  - Ví dụ: `feat(data): add dataset reader`, `docs(decisions): add 0001-chon-metric-chinh`, `build: add torch cu126 extra`.
  - Mô tả ngắn, thể mệnh lệnh, không chấm cuối, dòng đầu tối đa 72 ký tự. Mỗi commit chỉ làm một việc.
- **Tuyệt đối không** ghi công AI trong commit hoặc PR: không có `Co-Authored-By: Claude …`, không có `Generated with Claude Code` hay dòng tương tự của bất kỳ AI agent nào.
- Kết quả dùng cho báo cáo phải chạy từ một tag Git.
- Đổi `pyproject.toml` thì chạy `uv lock` và commit cả `uv.lock`.
- Luôn truyền `--extra` cho `uv sync`, vì thiếu extra thì uv gỡ PyTorch.

## Không được làm

- Không commit `data/`, `runs/`, `artifacts/`, checkpoint, `kaggle.json`, `.env` hoặc token.
- Không đọc hay in nội dung secret.
- Không xóa hay ghi đè file trong `data/`, `runs/` hoặc `artifacts/`.
