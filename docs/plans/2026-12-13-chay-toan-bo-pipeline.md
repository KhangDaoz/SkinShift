# Chạy toàn bộ pipeline theo proposal

- **Trạng thái:** Đang làm
- **Người phụ trách:** KhangDaoz
- **Ngày tạo:** 2026-12-13
- **Hạn:** 2026-12-13, 23h
- **Liên quan:** [`docs/overview/proposal.md`](../overview/proposal.md), ADR [0001](../decisions/0001-chia-tap.md)–[0006](../decisions/0006-do-net-anh.md)

## Mục tiêu

Viết code và chạy một lần toàn bộ pipeline trong proposal: chia tập, trích đặc trưng, E1, E2, E3 và phân tích lỗi. Lần chạy xuất phát từ một tag Git, chạy trên nhiều kernel Kaggle song song, và tuân theo mục "Tái lập kết quả" trong `AGENTS.md`.

## Phạm vi

- **Làm:**
  - Mô tả dữ liệu trong `docs/datasets/` và EDA tối thiểu để kiểm chứng các số liệu dùng trong ADR.
  - Viết code đọc dữ liệu, chia tập, trích đặc trưng, chọn cấu hình, đánh giá, E1–E3 và phân tích lỗi.
  - Tạo kernel Kaggle, chạy smoke, gắn tag, chạy chính thức và tải kết quả về `runs/`.
- **Không làm:** fine-tune backbone, thích ứng miền lúc chạy, bộ dữ liệu thứ ba, Grad-CAM, demo triển khai. Việc điền số liệu vào báo cáo làm sau, khi đã có kết quả.

## Quyết định đã chốt

Nhóm chốt các quyết định dưới đây ngày 13/12. Chi tiết, các lựa chọn đã cân nhắc và hệ quả nằm trong ADR tương ứng, đang ở trạng thái Đề xuất.

| Chủ đề | Quyết định | ADR |
| --- | --- | --- |
| Chia tập | HAM10000 chia train/val/test 70/15/15, nhóm theo `lesion_id`. PAD-UFES-20 chia train/calib/test 60/20/20, nhóm theo `patient_id`. Dùng `StratifiedGroupKFold`, seed 2026. File chia tập giữ cột nhãn gốc. | [0001](../decisions/0001-chia-tap.md) |
| Backbone | EfficientNet-B3, DINOv3 ConvNeXt, DINOv3 ViT-B/16, SigLIP 2 và Derm Foundation. Derm Foundation không giới hạn thời gian, chỉ làm mốc tham chiếu, không được chọn làm backbone chính và không dùng để kết luận H3. | [0002](../decisions/0002-backbone.md) |
| Lưới PCA | Một chiều của không gian tìm kiếm, lấy trong 16, 32, 64, 128, 256, 512 chiều, fit trên train. Proposal ghi 16–128, nên cần sửa proposal. | [0004](../decisions/0004-cau-hinh-bo-phan-loai.md) |
| Bộ phân loại | LR, KNN, SVM, XGBoost và TabPFN v2.5. Random search 30 lần thử cho mỗi bộ, cùng seed lấy mẫu cho mọi backbone và miền. | [0004](../decisions/0004-cau-hinh-bo-phan-loai.md) |
| Trường lâm sàng | Nhóm chung gồm tuổi và vị trí gom 5 nhóm. Tuổi 0 và `unknown` coi là thiếu. Nhóm riêng PAD-UFES-20 thêm `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation`. `UNK` điền giá trị phổ biến nhất của train, không thêm cờ thiếu. Bỏ giới, `biopsed` và 13 trường thiếu theo lớp. | [0003](../decisions/0003-truong-lam-sang.md) |
| Mất cân bằng lớp | Trọng số `balanced` cho LR, SVM, XGBoost và `balance_probabilities` cho TabPFN. KNN không có trọng số. Không lấy mẫu lại. Prior shift adjustment dùng prior đều cho mô hình có trọng số, dùng tỷ lệ train cho KNN. | [0004](../decisions/0004-cau-hinh-bo-phan-loai.md) |
| Conformal Prediction | Split conformal, $\alpha = 0{,}1$. LAC là hàm điểm chính, APS báo cáo thêm. Mondrian CP lấy ngưỡng riêng cho từng lớp. | [0005](../decisions/0005-conformal-prediction.md) |
| Ảnh mờ | Phương sai Laplacian trên ảnh xám resize về rộng 512 điểm ảnh. Ngưỡng là trung vị trên train PAD-UFES-20. | [0006](../decisions/0006-do-net-anh.md) |

## Sơ đồ kernel

Kaggle chạy được nhiều kernel CPU cùng lúc, nhưng mỗi lúc chỉ chạy 1 kernel GPU. Một phiên GPU có 2 card T4. Pipeline vì vậy dùng một chuỗi kernel GPU tuần tự, mỗi kernel dùng cả 2 card. Phần chỉ cần CPU chạy song song trên nhiều kernel CPU. Kernel chọn cấu hình nào thì cũng refit cấu hình tốt nhất của từng bộ phân loại trên cùng phần cứng và lưu dự đoán, nên bước gộp không phải fit lại.

| Kernel | Việc | Input | Phần cứng | Ước tính |
| --- | --- | --- | --- | --- |
| K0 `skinshift-splits` | Gộp nhãn, làm sạch trường lâm sàng, đo độ nét, chia tập | HAM10000, PAD-UFES-20 | CPU | 5 phút |
| G1 `skinshift-features` | Trích đặc trưng 4 backbone PyTorch, `torchrun` trên 2 card. Derm Foundation đã bỏ ([ADR 0007](../decisions/0007-bo-derm-foundation.md)) | K0, ảnh, trọng số gated | GPU T4 ×2 | 25 phút |
| P1 `skinshift-e1-cpu-<backbone>`, mỗi backbone một kernel | Chọn cấu hình E1 cho LR, KNN, SVM | K0, G1 | CPU | 20 phút |
| G2 `skinshift-e1-gpu` | Chọn cấu hình E1 cho XGBoost và TabPFN, 4 backbone chia cho 2 card | K0, G1 | GPU T4 ×2 | 90 phút |
| K1 `skinshift-e1-collect` | Gộp E1: chọn cấu hình tốt nhất mỗi backbone và miền, chỉ số kèm khoảng tin cậy, so mức suy giảm giữa các cặp backbone, chọn backbone chính | các P1, G2 | CPU | 10 phút |
| P2 `skinshift-e2-cpu` | E2 cho LR, KNN, SVM, hai bối cảnh | K0, G1, K1 | CPU | 30 phút |
| G3 `skinshift-e2-gpu` | E2 cho XGBoost và TabPFN, mỗi card một bối cảnh | K0, G1, K1 | GPU T4 ×2 | 60 phút |
| P3 `skinshift-e3` | E3 | K1 | CPU | 10 phút |
| P4 `skinshift-errors` | Phân tích lỗi | K0, G1, K1, ảnh | CPU | 20 phút |
| K2 `skinshift-e2-collect` | Gộp E2 | P2, G3 | CPU | 5 phút |

Thứ tự chạy:

1. K0.
2. G1.
3. Các P1 và G2 song song.
4. K1.
5. P2, G3, P3 và P4 song song.
6. K2.

Mỗi kernel gắn output của kernel trước qua `kernel_sources` và chỉ được push khi kernel trước đã ở trạng thái `complete`. Mọi kernel dùng file chia tập do K0 sinh ra, không chia lại. Đường găng là K0, G1, G2, K1, G3, K2, tổng khoảng 3 giờ chưa tính thời gian chờ cấp GPU.

## Các bước

### A. Code và kiểm tra trên máy cá nhân

- [x] A0. Viết `docs/datasets/ham10000.md`, `docs/datasets/pad-ufes-20.md` và notebook EDA cho hai bộ, kiểm chứng các số liệu dùng trong ADR 0001, 0003.
- [x] A1. Sửa lưới PCA trong proposal theo [ADR 0004](../decisions/0004-cau-hinh-bo-phan-loai.md).
- [x] A2. `src/skinshift/data/`: đọc HAM10000 và PAD-UFES-20, gộp về 5 lớp, gom vị trí, đo độ nét, chia tập.
- [x] A3. `src/skinshift/features/`: tải 5 backbone, tiền xử lý ảnh, trích vector. Làm ma trận đặc trưng lâm sàng: điền thiếu và one-hot, fit trên train.
- [x] A4. `src/skinshift/models/`: pipeline PCA cộng bộ phân loại, lưới cấu hình, chọn theo validation HAM10000 hoặc cross-validation theo bệnh nhân trên train PAD-UFES-20.
- [x] A5. `src/skinshift/evaluation/`: balanced accuracy, recall từng lớp, macro-F1, bootstrap theo nhóm và cho hiệu số, conformal (LAC, APS, Mondrian), prior shift adjustment.
- [x] A6. Ghi run theo `AGENTS.md`:
  - `run.json` ghi seed, lệnh chạy, commit và trạng thái dirty, phiên bản thư viện, GPU, hash dữ liệu và file chia tập.
  - Nếu chạy trên Kaggle, `run.json` ghi thêm slug, version của kernel và các input.
  - Mọi script ghi `log.txt`.
  - Dự đoán lưu kèm id mẫu.
- [x] A7. Viết các script trong `scripts/`, mỗi script có config riêng trong `configs/`:
  - `prepare_splits.py`, `extract_features.py`, `extract_derm_foundation.py`;
  - `train_domain_shift.py --backbone <tên> --classifiers <danh sách>` cho E1, `collect_domain_shift.py` gộp E1 và so các cặp backbone;
  - `train_clinical.py --setting {shift,in_domain} --classifiers <danh sách>` cho E2, `collect_clinical.py` gộp E2;
  - `evaluate_conformal.py` cho E3;
  - `analyze_errors.py`: confusion matrix, nhóm con, recall AK/SCC riêng trên ảnh ACK và ảnh SCC, UMAP, bộ phân loại miền, ca sai.
- [x] A8. Viết unit test cho `src/`. Code phải chạy được trên Python 3.12 ở máy cá nhân và Python 3.13 trong image Kaggle. Chạy `uv run ruff format .`, `uv run ruff check .`, `uv run pytest`, và mọi script với `--smoke --device cpu` theo thứ tự kernel.

### B. Smoke test trên Kaggle

- [x] B1. Viết `kaggle/run_chain.py` để điều phối chuỗi kernel từ máy cá nhân: push theo thứ tự phụ thuộc, kiểm tra trạng thái 30 giây một lần, xử lý kernel GPU bị `QUEUED` như ở mục Rủi ro, và tải output của mỗi kernel ngay khi nó xong.
- [x] B2. Tạo `kaggle/<kernel>/` cho mỗi kernel, gồm `kernel-metadata.json` và script chạy. Tải `google/derm-foundation` từ Hugging Face (tài khoản đã có quyền truy cập) rồi thêm vào một version mới của dataset `khangdaoz/skinshift-gated-weights`. Kernel dùng XGBoost từ 2.0 trở lên, vì từ bản này XGBoost trên GPU cho kết quả tất định.
- [x] B3. Push chuỗi kernel ở chế độ smoke, với `GIT_REF` là commit đầu nhánh. Kiểm tra `kernel_sources`, GPU, `run.json` và `log.txt`. Sửa lỗi rồi lặp lại cho tới khi cả chuỗi chạy xong.

### C. Lần chạy chính thức

- [ ] C1. Gắn tag `results-v3` trên commit của nhánh `feat/pipeline-end-to-end` (không merge trước, xem Nhật ký).
- [ ] C2. Push chuỗi kernel với `GIT_REF = results-v3` theo thứ tự ở trên.
- [ ] C3. Tải output mỗi kernel bằng `kaggle kernels output` vào một thư mục mới `runs/kaggle-<kernel>-v<version>/`.
- [ ] C4. Ghi bảng kết quả H1–H4, tag, slug và version của các kernel vào mục Kết quả.

## Mốc thời gian ngày 13/12

| Mốc | Việc phải xong |
| --- | --- |
| 16h | A1–A8 |
| 17h30 | B1–B3: chuỗi smoke chạy hết trên Kaggle |
| 20h30 | C1–C3: có đủ `metrics.json` của mọi kernel |
| 23h | Số liệu trong hai bản báo cáo lấy từ `results-v2`, biên dịch xong |

Nếu trễ mốc 17h30, cắt theo thứ tự trong proposal: giảm số backbone, bỏ Mondrian CP và phần minh họa vùng ảnh.

## Tiêu chí hoàn thành

- `ruff format`, `ruff check` và `pytest` không lỗi. Mọi script chạy `--smoke --device cpu` tới hết.
- Mọi kernel chạy từ tag `results-v3` và ở trạng thái `complete`.
- Mỗi output có `run.json`, `log.txt` và dự đoán từng mẫu. E1, E2 và E3 có `metrics.json` kèm khoảng tin cậy 95%.
- ADR 0001–0006 đã được thành viên nhóm duyệt.

## Rủi ro và câu hỏi mở

- **Thời gian:** viết mới toàn bộ code trong ngày nộp rất sát. Mốc 16h là điểm quyết định cắt phạm vi.
- **Chờ cấp GPU:** khi thử ngày 13/12, một kernel GPU chạy ngay, còn kernel thứ hai ở trạng thái `QUEUED` hơn 6 phút, kể cả sau khi kernel đầu đã xong. Kernel GPU chỉ push một lần rồi chờ, kể cả khi `QUEUED` lâu. Không xóa và không push thêm version (xem Nhật ký). Không mở notebook GPU trên web trong lúc chạy chuỗi. Quota GPU mỗi tuần là 30 giờ; cả chuỗi dùng khoảng 3 giờ, cộng thêm smoke test.
- **Thời gian fit:** ước tính dựa trên thời gian fit đo được với lưới nhỏ. XGBoost tới 1.000 cây và SVM với $C$ lớn có thể chậm hơn. Đo lại ở bước B3 trước khi chạy chính thức.

## Kết quả

Chưa có.

## Nhật ký

- 2026-12-13: tạo plan, chốt các quyết định thiết kế.
- 2026-12-13: nhóm quyết định không merge vào `main` trước lần chạy chính thức. Toàn bộ làm trên nhánh `feat/pipeline-end-to-end`, tag `results-v2` gắn trên commit của nhánh này. Bước C1 bỏ phần merge PR; PR mở sau hạn nộp để review.
- 2026-12-13: kernel thăm dò cho thấy image Kaggle có Python 3.13, torch 2.11, transformers 5.20, timm 1.0.30, XGBoost 3.4.1, scikit-learn 1.6.1, TensorFlow 2.21, umap-learn; thiếu `tabpfn`. Kernel G2, G3 cài `tabpfn==10.3.0` kèm `scikit-learn==1.6.1`. Máy cá nhân ghim cùng scikit-learn để file chia tập khớp. TabPFN 10.3 đòi chấp nhận license khi tải trọng số; dùng checkpoint trong `khangdaoz/skinshift-gated-weights` thì không cần.
- 2026-12-13: xong A0–A8. 12 unit test pass. Mọi script chạy `--smoke --device cpu` tới hết, trừ `extract_derm_foundation.py` (máy cá nhân không cài TensorFlow) và đường chạy `torchrun` của `train_*` (cần GPU); hai phần này kiểm ở B3. Kernel được sinh bởi `kaggle/run_chain.py` vào `kaggle/build/` (Git bỏ qua) thay vì commit từng thư mục `kaggle/<kernel>/`.
- 2026-12-13: smoke G1 version 1: bốn backbone PyTorch chạy được trên GPU (467 ảnh trong khoảng 20 giây). Derm Foundation lỗi vì SavedModel chỉ chạy trên CPU, mất khoảng 6 giây mỗi ảnh. Bỏ Derm Foundation theo [ADR 0007](../decisions/0007-bo-derm-foundation.md). G1 chạy `torchrun` trên 2 card. G1 bị `QUEUED` quá 3 phút hai lần, lần push thứ ba thì chạy.
- 2026-12-13: quy tắc xóa và push lại kernel GPU sau 3 phút `QUEUED` không hiệu quả. G1 và G2 lần lượt bị xóa 2 và 3 lần, và sau lần thứ ba Kaggle trả lỗi 429 (rate limit). Kernel GPU thường phải chờ hơn 3 phút mới được cấp máy, và xóa kernel làm mất chỗ trong hàng chờ. Đổi ngưỡng thành 15 phút, poll 60 giây một lần, và thêm thử lại với backoff khi gặp 429.
- 2026-12-13: G2 và G3 đều kẹt `QUEUED` ở version đầu (G2 hơn 50 phút), dù Active Events không có phiên GPU nào khác. Push thêm một version mà không xóa kernel thì cả hai được cấp GPU ngay. Bộ điều phối đổi sang cách này, sau 5 phút `QUEUED`.
- 2026-12-13: xong B3. Chuỗi smoke chạy hết trên Kaggle từ nhánh `feat/pipeline-end-to-end` (commit `feab608` cho G2 trở đi), mọi kernel ở trạng thái `complete`, kể cả `torchrun` trên 2 card T4 ở G1, G2, G3. Log chuỗi: `runs/kaggle-chain-20261213T081831Z.json`. Smoke chỉ có khoảng 470 ảnh nên chưa đo được thời gian fit của lần chạy đầy đủ.
- 2026-12-13: lần chạy chính thức từ `results-v2` (commit `5489747`): K0, G1 và 4 kernel P1 xong, nhanh hơn ước tính (G1 5 phút, mỗi P1 6–8 phút). G2 (version 3) lỗi sau 66 phút: cách chia job đưa cả 4 job học trên HAM10000 vào tiến trình 0, tiến trình 1 xong sớm rồi chờ quá timeout mặc định 30 phút của `torch.distributed`. Kết quả G2 mất vì chưa được gộp. Sửa: timeout 10 giờ, chia đều job HAM10000 và PAD-UFES-20 cho hai tiến trình (G2 và G3). Gắn tag mới `results-v3` và chạy lại cả chuỗi từ K0, để mọi kết quả đến từ một tag. `results-v2` không dùng cho báo cáo.
- 2026-12-13: G1 của `results-v3` kẹt `QUEUED`. Bộ điều phối push thêm version, lần thứ ba bị từ chối với lỗi `Maximum batch GPU session count of 2 reached`. Push version mới không hủy version đang xếp hàng mà chiếm thêm một trong hai phiên GPU batch của tài khoản. Lần G2, G3 "được cấp ngay" sau khi push lại trước đó nhiều khả năng chỉ là trùng lúc. Bộ điều phối bỏ hẳn việc push lại; `--running` cho phép theo dõi kernel đã push.
- 2026-12-13: các điểm triển khai chưa ghi trong ADR. TabPFN dùng số chiều PCA tốt nhất của XGBoost cùng kernel. Learning curve giữ PCA fit trên toàn bộ phần train của fold. Dự đoán không tính trên hàng train.
