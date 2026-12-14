# Chạy toàn bộ pipeline từ dữ liệu tới báo cáo

- **Trạng thái:** Đang làm
- **Người phụ trách:** ptit
- **Ngày tạo:** 2026-12-13
- **Hạn:** 2026-12-13, 23h
- **Liên quan:** [proposal](../overview/proposal.md), ADR [0001](../decisions/0001-chia-tap.md), [0002](../decisions/0002-backbone.md), [0003](../decisions/0003-truong-lam-sang.md), [0004](../decisions/0004-cau-hinh-bo-phan-loai.md), [0005](../decisions/0005-conformal-prediction.md), [0006](../decisions/0006-do-net-anh.md), [0007](../decisions/0007-bo-derm-foundation.md)

## Mục tiêu

Viết và chạy toàn bộ pipeline của proposal trên máy cá nhân (RTX 4090 24 GB, 20 luồng CPU, 31 GB RAM). Pipeline bắt đầu từ `data/HAM10000/` và `data/PAD-UFES-20/`, kết thúc ở các `metrics.json` và hình của E1, E2, E3 và phân tích lỗi. Mọi số liệu đưa vào báo cáo phải lấy từ một lần chạy có tag Git.

## Phạm vi

- **Làm:**
  - Chia tập (ADR 0001) và đo độ nét ảnh (ADR 0006).
  - Trích đặc trưng của bốn backbone PyTorch (ADR 0002, 0007).
  - E1, E2 và E3 với random search theo ADR 0003, 0004 và 0005.
  - Phân tích lỗi, bảng tổng hợp kết quả cho H1–H4, và hình cho `reports/figures/`.
- **Không làm:**
  - Derm Foundation (ADR 0007).
  - Fine-tune backbone, thích ứng miền lúc chạy, bộ dữ liệu thứ ba.
  - Grad-CAM, demo `app/` và `Dockerfile`. Chỉ làm khi báo cáo đã xong.

## Luồng chạy

Mỗi bước là một script trong `scripts/`, ghi vào `runs/<script>-<UTC>/` và đọc kết quả của bước trước qua `--inputs`. Bước sau chỉ chạy khi các bước nó phụ thuộc đã xong.

```text
S0 prepare_splits ──► S1 extract_features ──► S2 train_domain_shift (E1) ──► S3 collect_domain_shift
                                                                                   │ main_backbone.json
                              ┌────────────────────────────────────────────────────┼──────────────────┐
                              ▼                                                    ▼                  ▼
                   S4 train_clinical (E2) ──► S5 collect_clinical      S6 evaluate_conformal (E3)   S7 analyze_errors
                              └───────────────────────┬────────────────────────────┴──────────────────┘
                                                      ▼
                                             S8 report_results
```

| Bước | Script | Đọc | Ghi chính | Thiết bị |
| --- | --- | --- | --- | --- |
| S0 | `prepare_splits.py` | `data/` | `splits/ham10000.csv`, `splits/pad_ufes20.csv` (có `split`, `cv_fold`, `original_label`, `sharpness`, `sharpness_group`, `sharpness_tertile`), `splits/sharpness_thresholds.json` | CPU |
| S1 | `extract_features.py` | S0 | `features/<backbone>.npz` (`ids`, `X`) cho 4 backbone | GPU |
| S2 | `train_domain_shift.py` | S0, S1 | `<backbone>/{shift,baseline}/<clf>/{trials.csv, predictions.csv, learning_curve.csv, best.json, model.joblib}` | CPU + GPU |
| S3 | `collect_domain_shift.py` | S2 | `main_backbone.json`, `chosen/<backbone>/{shift,baseline}.csv`, `metrics.json`, hình E1 | CPU |
| S4 | `train_clinical.py` | S0, S1, S3 | `<backbone>/{shift,in_domain}-{image,clinical,both}/<clf>/…`, `clinical/…` | CPU + GPU |
| S5 | `collect_clinical.py` | S4 | `chosen.json`, `metrics.json`, hình E2 | CPU |
| S6 | `evaluate_conformal.py` | S3 | `metrics.json`, `alpha_curve.csv`, hình E3 | CPU |
| S7 | `analyze_errors.py` | S0, S1, S3 | `metrics.json`, `confident_errors.csv`, `all_models_wrong.csv`, hình | CPU |
| S8 | `report_results.py` | S3, S5, S6, S7 | `results.md`, `figures/` | CPU |

S4, S6 và S7 chỉ phụ thuộc S3 nên chạy song song được. S2 có thể chia theo backbone thành nhiều tiến trình chạy song song nếu đủ VRAM, rồi S3 gom lại qua `--inputs`.

## Các bước

### A. Hạ tầng code

- [x] Thêm dependency `opencv-python-headless` (đo độ nét) và `joblib` vào `pyproject.toml`, chạy `uv lock`, commit cả `uv.lock`.
- [x] Mở rộng `src/skinshift/runtime.py`:
  - `base_parser`: thêm `--inputs` và `--evaluate-test`.
  - `load_config`: khối `smoke` trong config ghi đè giá trị chính khi có `--smoke`.
  - `start_run`: tạo `--output-dir` mới, `log.txt` và `run.json` (lệnh, config, seed, commit, tag, trạng thái dirty, phiên bản thư viện, GPU, hash input).
  - `seed_everything`, `find_input`, `find_inputs`, `write_json` (hỗ trợ kiểu numpy).
- [x] `src/skinshift/data/`:
  - `common.py`: 5 lớp, 5 nhóm vị trí + `missing`, 6 triệu chứng, id mẫu `<domain>/<image_id>`.
  - `ham10000.py`, `pad_ufes20.py`: đọc metadata, gộp nhãn, giữ nhãn gốc, coi tuổi 0 là thiếu, gom vị trí.
  - `splits.py`: `StratifiedGroupKFold` 20 fold rồi gom fold (ADR 0001).
  - `sharpness.py`: phương sai Laplacian sau khi resize về rộng 512 (ADR 0006).
  - `loading.py`: đọc file chia tập.
- [x] `src/skinshift/features/`:
  - `backbones.py`: 4 backbone, resize cạnh ngắn bicubic, cắt giữa, `pooler_output` hoặc GAP (ADR 0002).
  - `clinical.py`: bộ mã hóa fit trên train, với tập trường `common` và `pad` (ADR 0003).
- [x] `src/skinshift/models/`:
  - `classifiers.py`: không gian tìm kiếm, trọng số lớp, SVM được bọc `CalibratedClassifierCV`, XGBoost early stopping trên 10% train tách theo nhóm (ADR 0004).
  - `search.py`: PCA fit trên train của mỗi lần chia, random search cùng seed, learning curve.
  - `experiment.py`: chọn cấu hình, refit trên toàn train, ghi dự đoán từng mẫu.
- [x] `src/skinshift/evaluation/`:
  - `metrics.py`: balanced accuracy, macro-F1, recall từng lớp, bootstrap theo nhóm, khoảng tin cậy của hiệu số.
  - `conformal.py`: LAC, APS, Mondrian (ADR 0005).
  - `prior.py`: prior shift adjustment.
  - `results.py`: đọc `best.json` và `predictions.csv`.
- [x] `tests/`: test chia tập không rò nhóm, bộ mã hóa lâm sàng chỉ fit trên train, ngưỡng conformal, bootstrap, và tính tái lập của `sample_trials`.

### B. Script và config

- [x] Viết 9 script S0–S8 và config tương ứng trong `configs/`. Mỗi config có `seed: 2026` và một khối `smoke`.
- [x] `train_domain_shift.json` và `train_clinical.json`:
  - `pca_dims` gồm 16, 32, 64, 128, 256, 512; `n_trials` là 30; `learning_curve` gồm 0,1, 0,25, 0,5, 0,75, 1.
  - `n_jobs`: 16 khi chạy một tiến trình. Khi chạy S2 thành 4 tiến trình song song (mỗi backbone một tiến trình), đặt 4 cho mỗi tiến trình để tổng không vượt 20 luồng.
  - `tabpfn_model_path`: đường dẫn tới `tabpfn-v2.5-classifier-v2.5_default.ckpt` trong cache Hugging Face. Bắt buộc, vì `tabpfn` 10.3 mặc định tải bản v3.5, bản này đòi chấp nhận license riêng và khác với TabPFN v2.5 trong proposal.
- [x] `evaluate_conformal.json`: `alpha` 0,1; `alpha_curve` từ 0,05 tới 0,3; hàm điểm `lac` và `aps`; 2.000 lần bootstrap.
- [x] Chỉ đọc test khi có `--evaluate-test`. Không có cờ này, script chỉ chọn cấu hình và ghi dự đoán trên val, calib.

### C. Kiểm tra

- [x] `uv run ruff format .`, `uv run ruff check .` và `uv run pytest` đều pass.
- [ ] Chạy cả chuỗi S0–S8 với `--smoke --device cpu`, rồi với `--smoke --device cuda`. Script nào cũng phải chạy tới dòng `Done`.
- [x] Đo thời gian mỗi bước ở smoke, rồi ước lượng thời gian chạy đầy đủ, ghi vào Nhật ký. Phần dễ tốn thời gian nhất là XGBoost: 30 lần thử × 6 lần fit (1 val HAM10000 + 5 fold PAD-UFES-20) × 4 backbone.
- [x] Nếu ước lượng cho thấy không kịp 23h, cắt theo thứ tự sau và ghi vào Nhật ký cùng phần hạn chế của báo cáo:
  1. Giảm `n_trials` từ 30 xuống 15 cho mọi bộ phân loại, để ngân sách vẫn bằng nhau.
  2. Chỉ giữ learning curve cho backbone chính.
  3. Bỏ Mondrian CP.

  Giữ đủ 4 backbone cho H3.

### D. Chạy đầy đủ

- [x] Tạo tag, ví dụ `results-v1`, trên commit đã qua mục C. Chạy toàn bộ từ tag này, với working tree sạch.
- [x] Chạy S0–S8 với `--device cuda --evaluate-test`. Ví dụ S2:

  ```bash
  uv run python scripts/train_domain_shift.py \
    --data-dir data \
    --inputs runs/prepare_splits-<UTC> runs/extract_features-<UTC> \
    --output-dir runs/train_domain_shift-$(date -u +%Y%m%dT%H%M%SZ) \
    --config configs/train_domain_shift.json \
    --backbones efficientnet_b3 dinov3_convnext_tiny dinov3_vitb16 siglip2_base \
    --classifiers lr knn svm xgboost tabpfn \
    --device cuda --evaluate-test
  ```

- [x] Chạy S2 thành 4 tiến trình song song, mỗi tiến trình một backbone, với `n_jobs` là 4. Rồi S3 gom cả 4 thư mục qua `--inputs`. Sau S3, chạy song song S4, S6 và S7.
- [x] Ghi thư mục `runs/` của từng bước vào Nhật ký.

### E. Đưa kết quả vào báo cáo

- [x] Chép hình từ S8 sang `reports/figures/`, chép số từ `metrics.json` và `results.md` vào Chương 5 của `main-en.tex` và `main-vi.tex`.
- [x] Cập nhật proposal theo ADR: bỏ Derm Foundation, sửa PCA thành 16–512 chiều.
- [x] Viết mục Hạn chế của báo cáo, gồm:
  - HAM10000 không có mã bệnh nhân (ADR 0001).
  - `akiec` không tương đương hoàn toàn ACK và SCC.
  - `UNK` của `grew` và `changed` vẫn mang thông tin về nhãn (ADR 0003).
  - Validation HAM10000 vừa dùng để chọn cấu hình vừa làm tập hiệu chuẩn (ADR 0005).
  - Không dùng Derm Foundation (ADR 0007).
  - Các phần đã cắt ở mục C, nếu có.
- [ ] Biên dịch `latexmk -xelatex main-vi.tex main-en.tex`.

## Tiêu chí hoàn thành

- Ruff và pytest pass. Cả chuỗi S0–S8 chạy hết với `--smoke` trên CPU và trên CUDA.
- Có một lần chạy đầy đủ từ tag Git. Mỗi bước có `run.json`, `log.txt`, `metrics.json`, và dự đoán từng mẫu nếu bước đó có.
- `metrics.json` của S3, S5 và S6 có khoảng tin cậy 95% bootstrap theo nhóm cho mọi chỉ số và hiệu số dùng để kết luận H1–H4.
- S0 xác nhận không có nhóm nào nằm ở hai phần. PCA, chuẩn hóa, điền thiếu, ngưỡng độ nét và early stopping chỉ fit trên train của từng lần chia, và có test tự động cho phần chia tập và bộ mã hóa lâm sàng.
- `main_backbone.json` được chọn chỉ từ validation HAM10000.
- `results.md` có đủ bảng H1–H4, và hình E1, E2, E3 cùng hình phân tích lỗi đã nằm trong `reports/figures/`.

## Rủi ro và câu hỏi mở

- Thời gian chạy E1 trên dữ liệu thật chưa đo được. Quy tắc cắt phạm vi nằm ở mục C.

## Nhật ký

- 2026-12-13: tạo plan và ADR 0001–0007.
- 2026-12-13: kiểm tra môi trường. `uv sync --locked` khớp lock, GPU RTX 4090 hoạt động. `HF_TOKEN` trong `.env` truy cập được mọi model gated. Bốn backbone và checkpoint TabPFN v2.5 đã có trong cache và chạy được offline. Còn thiếu `opencv-python-headless`.
- 2026-12-13: đo trên dữ liệu giả cùng kích thước train HAM10000 (6.830 mẫu, 521 cột):
  - TabPFN v2.5: 32 giây, 3,3 GB VRAM.
  - SVM với $C$ = 1.000: tối đa 20 giây.
  - XGBoost sâu nhất: 3 giây (dừng sớm trên dữ liệu ngẫu nhiên, nên dữ liệu thật sẽ lâu hơn).
  - RAM: khoảng 0,6 GB mỗi tiến trình.

  Từ đó, 16 tiến trình CPU dùng khoảng 10 GB RAM, và 4 tiến trình S2 song song vừa 24 GB VRAM.
- 2026-12-13: ước lượng dung lượng đĩa. Ổ `/` còn 24 GB trống (đã dùng 98%).
  - `model.joblib` đo trên dữ liệu giả cùng kích thước: TabPFN 252 MB, SVM đã hiệu chuẩn 107 MB, KNN 14 MB, XGBoost 6 MB, LR dưới 1 MB.
  - Một lần chạy đầy đủ cần khoảng 3 GB: đặc trưng 185 MB, E1 khoảng 1,8 GB, E2 khoảng 0,9 GB, phần còn lại không đáng kể.
  - Hai lần chạy đầy đủ cộng các lần smoke cần dưới 8 GB, vừa với dung lượng còn trống. Nếu thiếu, `uv cache prune` giải phóng được một phần trong 12 GB cache của uv.
- 2026-12-13: viết xong mục A và B. Thêm theo yêu cầu bổ sung:
  - `predictions.csv` ghi `id`, `group`, `split`, `y_true`, `y_pred` và xác suất 5 lớp.
  - `model.joblib` lưu cả Pipeline. XGBoost lưu thêm `model.json`.
  - S2 và S4 nhận `--resume`, bỏ qua thư mục bộ phân loại đã có `best.json`.
- 2026-12-13: smoke S0–S8 chạy hết trên CUDA. Đo trên dữ liệu thật (thư mục `runs/timing/`, không dùng cho báo cáo):
  - S0: khoảng 6 phút, chủ yếu do đọc ảnh từ đĩa lần đầu.
  - S1: 2,6 phút cho 4 backbone (EfficientNet-B3 70 giây, ba backbone còn lại 26–34 giây).
  - S2 với 4 lần thử, một backbone (DINOv3 ViT-B/16), không learning curve: 7,3 phút. Phần lớn thời gian là PCA dạng full SVD và refit. Một lần fit SVM trên train HAM10000 mất tối đa 50 giây, XGBoost tối đa 11 giây, TabPFN 19 giây.
  - Ước lượng chạy đầy đủ: S2 khoảng 25 phút khi chạy 4 tiến trình song song, S4 khoảng 30–40 phút, cả chuỗi khoảng 1,5 giờ. Kịp hạn nên giữ nguyên phạm vi, không cắt theo mục C.

- 2026-12-13: smoke CPU dừng sau S0–S3 theo yêu cầu, để dành CPU cho lần chạy đầy đủ. Mục C vì vậy chỉ đạt một phần: chuỗi S0–S8 đã qua trên CUDA, còn trên CPU mới qua S0–S3.
- 2026-12-13: chạy đầy đủ từ tag `results-v4` (commit `4d8f15b`), stamp `20261213T114711Z`, xong lúc 20:29.
  - Lần chạy S2 đầu tiên làm quá tải CPU (load khoảng 85 trên 20 luồng), vì BLAS của mỗi tiến trình con tự mở nhiều luồng. Đã dừng rồi chạy tiếp bằng `--resume`, giới hạn ở `taskset -c 0-17` (90% số luồng) với `OMP_NUM_THREADS=1` và các biến BLAS tương tự.
  - `run.json` của cả 4 thư mục S2 ghi `git.dirty=True` ở lần khởi chạy đầu (11:49:57Z), vì lúc đó có một file đang sửa. Mọi lần `--resume` (11:58:55Z, và 12:48:46Z với `siglip2_base`) ghi `dirty=False`, và không có `best.json` nào được ghi trước 11:58:55Z. Vì vậy mọi kết quả S2 đến từ tag sạch. Các bước còn lại đều `dirty=False`.
  - S2 `siglip2_base` bị CUDA OOM ở XGBoost lúc 19:36 khi 4 tiến trình cùng dùng GPU. Đã chạy lại bằng `--resume` khi còn tối đa 2 tiến trình, xong 10/10 bộ phân loại lúc 19:54.
  - Để tránh OOM, S4 chạy thành 2 đợt, mỗi đợt 3 setting với `--n-jobs 6`: các setting `shift-*` (19:55–20:10), rồi các setting `in_domain-*` (20:10–20:27).
  - Backbone chính chọn theo validation HAM10000 là `siglip2_base` (TabPFN, 0,771).
  - Thư mục `runs/`: `prepare_splits-20261213T114711Z`, `extract_features-20261213T114711Z`, `train_domain_shift-20261213T114711Z-<backbone>` (4 thư mục), `collect_domain_shift-20261213T114711Z`, `train_clinical-20261213T114711Z-<setting>` (6 thư mục), `collect_clinical-20261213T114711Z`, `evaluate_conformal-20261213T114711Z`, `analyze_errors-20261213T114711Z`, `report_results-20261213T114711Z`.
- 2026-12-13: đưa hình, bảng (`reports/tables/` và bản dấu phẩy thập phân `reports/tables-vi/`) và nội dung Chương 5, Kết luận vào hai bản báo cáo. `xelatex` biên dịch được cả hai bản. Máy chưa có `biber`, nên trích dẫn chưa được giải và `latexmk` chưa chạy hết.
- 2026-12-13: hai bản báo cáo còn 31 khung nháp mỗi bản (`\draft{}` ở bản tiếng Anh, `
hap{}` ở bản tiếng Việt): bìa, tóm tắt, phân công, Chương 1–4 và Phụ lục A. Plan này chỉ đưa kết quả vào Chương 5, mục Hạn chế và Kết luận, nên các phần trên chưa được viết.
- 2026-12-13: đổi tên tag của lần chạy đầy đủ từ `results-v3` thành `results-v4`, vì remote đã có một tag `results-v3` khác trỏ tới commit `bfc6b4b`. Tag mới vẫn trỏ tới `4d8f15b`. Các file `run.json` trong `runs/` vẫn ghi tên cũ `results-v3`. Căn cứ để tái lập là commit `4d8f15b` được ghi trong cùng file đó.
