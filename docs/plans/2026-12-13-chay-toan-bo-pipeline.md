# Chạy toàn bộ pipeline theo proposal

- **Trạng thái:** Nháp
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

| Kernel | Việc | Input | Phần cứng | Ước tính |
| --- | --- | --- | --- | --- |
| K0 `skinshift-splits` | Gộp nhãn, làm sạch trường lâm sàng, đo độ nét, chia tập | HAM10000, PAD-UFES-20 | CPU | 5 phút |
| K1a `skinshift-features` | Trích đặc trưng 4 backbone PyTorch | K0, ảnh, trọng số gated | GPU T4 | 20–30 phút |
| K1b `skinshift-features-derm` | Trích đặc trưng Derm Foundation bằng TensorFlow | K0, ảnh, trọng số Derm Foundation | GPU T4 | 20–30 phút |
| K2 `skinshift-e1-<backbone>`, mỗi backbone một kernel | Chọn cấu hình và E1 | K0, K1a hoặc K1b | GPU T4 | 50 phút |
| K3 `skinshift-e1-merge` | Gộp E1, chọn backbone chính, so mức suy giảm giữa các cặp backbone | các K2 | CPU | 5 phút |
| K4a `skinshift-e2-shift` | E2, bối cảnh đổi miền | K0, K1a, K3 | GPU T4 | 40 phút |
| K4b `skinshift-e2-in-domain` | E2, bối cảnh cùng miền PAD-UFES-20 | K0, K1a, K3 | GPU T4 | 45 phút |
| K4c `skinshift-e3` | E3 | K3 | CPU | 10 phút |
| K4d `skinshift-errors` | Phân tích lỗi | K0, K1a, K3, ảnh | CPU | 20 phút |

Thứ tự chạy:

1. K0.
2. K1a và K1b song song.
3. Các K2 song song.
4. K3.
5. K4a, K4b, K4c và K4d song song.

Mỗi kernel gắn output của kernel trước qua `kernel_sources` và chỉ được push khi kernel trước đã ở trạng thái `complete`. Trong mỗi kernel, các bộ phân loại scikit-learn chạy song song trên CPU, còn XGBoost và TabPFN chạy trên GPU. Mọi kernel dùng file chia tập do K0 sinh ra, không chia lại.

## Các bước

### A. Code và kiểm tra trên máy cá nhân

- [ ] A0. Viết `docs/datasets/ham10000.md`, `docs/datasets/pad-ufes-20.md` và notebook EDA cho hai bộ, kiểm chứng các số liệu dùng trong ADR 0001, 0003.
- [ ] A1. Sửa lưới PCA trong proposal theo [ADR 0004](../decisions/0004-cau-hinh-bo-phan-loai.md).
- [ ] A2. `src/skinshift/data/`: đọc HAM10000 và PAD-UFES-20, gộp về 5 lớp, gom vị trí, đo độ nét, chia tập.
- [ ] A3. `src/skinshift/features/`: tải 5 backbone, tiền xử lý ảnh, trích vector. Làm ma trận đặc trưng lâm sàng: điền thiếu và one-hot, fit trên train.
- [ ] A4. `src/skinshift/models/`: pipeline PCA cộng bộ phân loại, lưới cấu hình, chọn theo validation HAM10000 hoặc cross-validation theo bệnh nhân trên train PAD-UFES-20.
- [ ] A5. `src/skinshift/evaluation/`: balanced accuracy, recall từng lớp, macro-F1, bootstrap theo nhóm và cho hiệu số, conformal (LAC, APS, Mondrian), prior shift adjustment.
- [ ] A6. Ghi run theo `AGENTS.md`:
  - `run.json` ghi seed, lệnh chạy, commit và trạng thái dirty, phiên bản thư viện, GPU, hash dữ liệu và file chia tập.
  - Nếu chạy trên Kaggle, `run.json` ghi thêm slug, version của kernel và các input.
  - Mọi script ghi `log.txt`.
  - Dự đoán lưu kèm id mẫu.
- [ ] A7. Viết các script trong `scripts/`, mỗi script có config riêng trong `configs/`:
  - `prepare_splits.py`, `extract_features.py`, `extract_derm_foundation.py`;
  - `train_domain_shift.py --backbone <tên>` cho E1, `compare_backbones.py`;
  - `train_clinical.py --setting {shift,in_domain}` cho E2, `evaluate_conformal.py` cho E3;
  - `analyze_errors.py`: confusion matrix, nhóm con, recall AK/SCC riêng trên ảnh ACK và ảnh SCC, UMAP, bộ phân loại miền, ca sai.
- [ ] A8. Viết unit test cho `src/`. Chạy `uv run ruff format .`, `uv run ruff check .`, `uv run pytest`, và mọi script với `--smoke --device cpu` theo thứ tự kernel.

### B. Smoke test trên Kaggle

- [ ] B1. Tạo `kaggle/<kernel>/` cho mỗi kernel, gồm `kernel-metadata.json` và script chạy. Đưa trọng số Derm Foundation vào dataset trọng số gated.
- [ ] B2. Push chuỗi kernel ở chế độ smoke, với `GIT_REF` là commit đầu nhánh. Kiểm tra `kernel_sources`, GPU, `run.json` và `log.txt`. Sửa lỗi rồi lặp lại cho tới khi cả chuỗi chạy xong.

### C. Lần chạy chính thức

- [ ] C1. Merge nhánh vào `main` qua PR, gắn tag `results-v2` trên commit đã merge.
- [ ] C2. Push chuỗi kernel với `GIT_REF = results-v2` theo thứ tự ở trên.
- [ ] C3. Tải output mỗi kernel bằng `kaggle kernels output` vào một thư mục mới `runs/kaggle-<kernel>-v<version>/`.
- [ ] C4. Ghi bảng kết quả H1–H4, tag, slug và version của các kernel vào mục Kết quả.

## Mốc thời gian ngày 13/12

| Mốc | Việc phải xong |
| --- | --- |
| 16h | A1–A8 |
| 17h30 | B1–B2: chuỗi smoke chạy hết trên Kaggle |
| 20h | C1–C3: có đủ `metrics.json` của mọi kernel |
| 23h | Số liệu trong hai bản báo cáo lấy từ `results-v2`, biên dịch xong |

Nếu trễ mốc 17h30, cắt theo thứ tự trong proposal: giảm số backbone, bỏ Mondrian CP và phần minh họa vùng ảnh.

## Tiêu chí hoàn thành

- `ruff format`, `ruff check` và `pytest` không lỗi. Mọi script chạy `--smoke --device cpu` tới hết.
- Mọi kernel chạy từ tag `results-v2` và ở trạng thái `complete`.
- Mỗi output có `run.json`, `log.txt` và dự đoán từng mẫu. E1, E2 và E3 có `metrics.json` kèm khoảng tin cậy 95%.
- ADR 0001–0006 đã được thành viên nhóm duyệt.

## Rủi ro và câu hỏi mở

- **Thời gian:** viết mới toàn bộ code trong ngày nộp rất sát. Mốc 16h là điểm quyết định cắt phạm vi.
- **Derm Foundation:**
  - Đây là SavedModel TensorFlow, ảnh vào 448×448, vector 6144 chiều, nên cần kernel riêng.
  - Trọng số trên Hugging Face bị gated, nên phải tải trước vào dataset Kaggle riêng.
  - Model có thể đã thấy HAM10000 hoặc PAD-UFES-20, nên kết quả của nó phải ghi rõ rủi ro rò rỉ.
- **Giới hạn Kaggle:** số phiên GPU chạy đồng thời và quota GPU mỗi tuần có hạn, chưa kiểm. Nếu chạy được đủ kernel cùng lúc, cả chuỗi mất khoảng 2,5–3 giờ. Nếu chỉ chạy được 2 phiên GPU, 5 kernel K2 phải chia thành 3 đợt, cả chuỗi tăng lên khoảng 4,5 giờ và trễ mốc 20h.
- **Thời gian fit:** ước tính dựa trên thời gian fit đo được với lưới nhỏ. XGBoost tới 1.000 cây và SVM với $C$ lớn có thể chậm hơn. Đo lại ở bước B2 trước khi chạy chính thức.
- **Chia tập phụ thuộc phiên bản scikit-learn:** máy cá nhân và Kaggle có thể chia khác nhau với cùng seed. Mọi số liệu báo cáo dùng file chia tập do K0 sinh trên Kaggle.
- **GPU không tất định:** XGBoost và TabPFN trên GPU có thể lệch nhẹ giữa các lần chạy. Ghi điều này trong báo cáo, và so các cấu hình trên cùng seed, cùng cách chia tập.
- **HAM10000 không có mã bệnh nhân:** một bệnh nhân có nhiều tổn thương vẫn có thể có ảnh ở cả train và test. Ghi vào phần hạn chế.

## Kết quả

Chưa có.

## Nhật ký

- 2026-12-13: tạo plan, chốt các quyết định thiết kế.
