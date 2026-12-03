# SafeScreenAI

Repo huấn luyện mô hình cho môn Machine Learning. Pipeline đầu tiên huấn luyện một CNN nhỏ trên byte UTF-8 để phân loại bình luận độc hại trong ViCTSD. Nhóm có thể chạy trên CPU, một GPU hoặc hai T4 từ cùng mã nguồn.

## Bố cục

```text
configs/victsd.json          Cấu hình thí nghiệm được lưu trong Git
scripts/train_victsd.py     Đọc CSV, huấn luyện, đánh giá và lưu kết quả
notebooks/kaggle_train.ipynb Notebook mẫu để clone và gọi script
docs/idea.md                Đề cương SafeScreenAI
data/                       Dữ liệu cục bộ, Git bỏ qua
runs/                       Kết quả cục bộ, Git bỏ qua
pyproject.toml, uv.lock     Môi trường công cụ tải dữ liệu
```

## Chạy trên Kaggle

1. Commit và push các thay đổi lên GitHub của nhóm. Mỗi thành viên dùng nhánh riêng và mở PR vào `main`. Khi chốt thí nghiệm để báo cáo, tạo tag trên commit tương ứng và push tag lên GitHub.
2. Tạo Kaggle Notebook từ [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) bằng cách import file hoặc chép các cell vào notebook mới. Bật **Internet** để clone, chọn **GPU T4 ×2** ở **Accelerator**. Notebook dùng Python và PyTorch của image Kaggle. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [Kaggle Docker images](https://github.com/Kaggle/docker-python)
3. **Add Input** bộ dữ liệu ViCTSD. Điền `DATA_DIR` bằng thư mục chứa `ViCTSD_train.csv` và `ViCTSD_valid.csv` dưới `/kaggle/input`. Để đánh giá test, cần thêm `ViCTSD_test.csv` trong cùng thư mục. Notebook hiển thị các đường dẫn tìm thấy nếu `DATA_DIR` chưa đúng. ViCTSD dành cho nghiên cứu. Nếu nhóm tự tạo Kaggle Dataset cho bài học, kiểm tra điều kiện chia sẻ của nguồn và cấp quyền riêng cho thành viên cần truy cập. [ViCTSD](https://huggingface.co/datasets/tarudesu/ViCTSD) · [Kaggle Datasets](https://www.kaggle.com/docs/datasets)
4. Điền `REPO_URL`, `GIT_REF` và chạy các cell. `GIT_REF` nhận tên nhánh hoặc tag. Với repo riêng tư, tạo một token GitHub có quyền đọc repo, thêm token vào **Kaggle Secrets**, cấp quyền cho notebook và điền tên secret ở `GITHUB_SECRET`. Với fine-grained token, chọn đúng repo và quyền **Contents: Read-only**. Điền URL GitHub bình thường trong `REPO_URL`. [GitHub token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens) · [Kaggle Secrets](https://www.kaggle.com/product-feedback/114053)
5. Giữ `SMOKE = True` ở lần đầu để thử một epoch với 128 dòng mỗi split được dùng. Sau đó đổi `SMOKE = False` để chạy toàn bộ dữ liệu và dùng **Save & Run All** để Kaggle chạy lại từ phiên sạch và lưu output. Đặt `EVALUATE_TEST = True` sau khi đã chốt cấu hình. [Kaggle notebook versions](https://www.kaggle.com/docs/notebooks)

`NUM_GPUS = 0` chạy CPU, `1` chạy một GPU, `2` chạy DDP với một tiến trình mỗi GPU. CUDA dùng FP16. `batch_size` là số mẫu mỗi tiến trình, nên với hai GPU, batch toàn cục là `2 × batch_size`. Khi so sánh tốc độ, giữ batch toàn cục cố định. CNN mẫu nhỏ nên ưu tiên smoke test để kiểm tra đường chạy DDP trước khi dành quota cho mô hình lớn hơn. [PyTorch torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html) · [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html)

## Chạy trên máy cá nhân

Từ thư mục repo, đồng bộ công cụ tải dữ liệu rồi cài PyTorch CPU vào môi trường cục bộ. Trên máy Linux có GPU, chọn wheel CUDA phù hợp với driver theo hướng dẫn PyTorch. Khi dùng môi trường cục bộ, gọi trực tiếp Python trong `.venv` sau khi cài PyTorch. [uv sync](https://docs.astral.sh/uv/concepts/projects/sync/) · [Cài PyTorch](https://pytorch.org/get-started/locally/)

```bash
uv sync --locked
uv run --locked hf download tarudesu/ViCTSD --repo-type dataset \
  --include 'ViCTSD_*.csv' --local-dir data/ViCTSD
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu 'torch>=2.4'
.venv/bin/python scripts/train_victsd.py --device cpu --smoke \
  --data-dir data/ViCTSD --output-dir runs/victsd-smoke
```

Nếu đã có ba file CSV trong `data/ViCTSD`, bỏ qua lệnh tải. Dùng thư mục output mới mỗi lần chạy. Trên máy hai GPU có thể gọi cùng script bằng `.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=2` và đổi sang `--device cuda`.

## Chia sẻ kết quả trong nhóm

Kaggle ghi mỗi lần chạy vào `/kaggle/working/runs/victsd-…`. `run.json` chứa Git commit, cấu hình, phiên bản PyTorch/CUDA, số GPU và SHA-256 của file dữ liệu. `metrics.json` lưu macro-F1, precision/recall/F1 của lớp toxic và ma trận nhầm lẫn. `best.pt` là trọng số của epoch có validation macro-F1 cao nhất. Trong báo cáo, ghi tag Git và liên kết phiên bản Kaggle đã lưu để thành viên khác tìm lại cấu hình và checkpoint.
