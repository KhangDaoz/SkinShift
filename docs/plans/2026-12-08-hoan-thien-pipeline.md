# Hoàn thiện pipeline SkinShift theo proposal

- **Trạng thái:** Xong, chờ duyệt
- **Người phụ trách:** KhangDaoz (AI agent soạn bản thử, người trong nhóm duyệt ở lượt cuối)
- **Ngày tạo:** 2026-12-08
- **Hạn:** 2026-12-13
- **Liên quan:** [`docs/overview/proposal.md`](../overview/proposal.md), nhánh `exp/trial-full-pipeline`

## Mục tiêu

Làm một bản hoàn thiện thử của toàn bộ đề tài: từ mô tả dữ liệu, EDA, chia tập, trích đặc trưng tới ba thí nghiệm E1–E3, phân tích lỗi và báo cáo hai bản. Bản thử giúp nhóm thấy pipeline chạy hết từ đầu đến cuối và có số liệu thật để duyệt các quyết định còn mở.

## Phạm vi

- **Làm:** mô tả hai bộ dữ liệu; EDA; chia tập; trích đặc trưng bằng các backbone giữ nguyên; chọn cấu hình bộ phân loại; E1, E2, E3; phân tích lỗi; ADR cho các quyết định còn mở (trạng thái Đề xuất); điền kết quả vào `reports/main-vi.tex` và `reports/main-en.tex`.
- **Không làm:** fine-tune backbone; thích ứng miền lúc chạy; bộ dữ liệu thứ ba. Demo triển khai chỉ làm khi báo cáo xong.

## Ràng buộc môi trường

Máy cá nhân không có GPU (16 luồng CPU, 13 GB RAM) và lên 96°C khi trích đặc trưng. Mọi lần chạy cho báo cáo vì vậy chạy trên Kaggle (một GPU T4, 4 nhân CPU), đẩy bằng Kaggle CLI qua `notebooks/kaggle_pipeline.py`, rồi tải kết quả về `runs/`. Máy cá nhân chỉ chạy smoke test, EDA và biên dịch báo cáo.

## Các bước

- [x] 1. Thêm dependency, module đọc dữ liệu và gộp nhãn cho hai bộ
- [x] 2. `docs/datasets/ham10000.md`, `docs/datasets/pad-ufes-20.md`
- [x] 3. EDA hai bộ, biểu đồ vào `reports/figures/`
- [x] 4. `scripts/prepare_splits.py`: gộp nhãn, làm sạch trường lâm sàng, đo độ nét, chia tập theo nhóm
- [x] 5. ADR: trường lâm sàng, cách chia tập, tiền xử lý ảnh và danh sách backbone
- [x] 6. `scripts/extract_features.py`: trích đặc trưng cho từng backbone
- [x] 7. Module đánh giá: chỉ số, bootstrap theo nhóm, conformal prediction, prior shift adjustment; unit test
- [x] 8. `scripts/train_domain_shift.py`: chọn cấu hình và thí nghiệm E1
- [x] 9. `scripts/train_clinical.py`: thí nghiệm E2
- [x] 10. `scripts/evaluate_conformal.py`: thí nghiệm E3
- [x] 11. `scripts/analyze_errors.py`: confusion matrix, nhóm con, UMAP, bộ phân loại miền, ca sai; `scripts/compare_backbones.py`: hiệu mức suy giảm giữa các cặp backbone
- [x] 12. ADR: mất cân bằng lớp, lưới PCA và siêu tham số, độ nét, conformal prediction
- [x] 13. Điền báo cáo hai bản, biên dịch bằng `latexmk`

## Tiêu chí hoàn thành

- Mọi script chạy `--smoke --device cpu` tới hết và chạy đầy đủ trên CPU.
- Mỗi thí nghiệm có `metrics.json` kèm khoảng tin cậy 95%.
- `uv run ruff format .`, `uv run ruff check .` và `uv run pytest` không lỗi.
- Hai bản báo cáo biên dịch được và dùng số liệu từ `metrics.json`.

## Rủi ro và câu hỏi mở

- Derm Foundation là model TensorFlow và có rủi ro rò rỉ. Bỏ qua và ghi ADR 0003.
- TabPFN v2.5 chạy chậm trên CPU với vài nghìn mẫu. Nếu quá chậm thì giới hạn số mẫu ngữ cảnh hoặc chỉ chạy cấu hình mặc định.
- Số liệu trong bản thử chưa chạy từ tag Git. Trước khi nộp, nhóm cần gắn tag và chạy lại.
- Kernel Kaggle chạy một GPU. Đường chạy DDP (`torchrun`, 2 GPU) của `extract_features.py` chưa được kiểm.

## Kết quả

Lần chạy dùng cho báo cáo: tag `results-v1` (commit `e16d7ee`), kernel Kaggle `khangdaoz/skinshift-pipeline` phiên bản 2, kết quả tải về `runs/kaggle-skinshift-pipeline-v2/`. So sánh ghép cặp giữa các backbone chạy trên máy từ dự đoán đã tải về (`runs/compare_backbones-*`).

| Giả thuyết | Kết luận | Số liệu chính (test PAD-UFES-20) |
| --- | --- | --- |
| H1 | Xác nhận | BA mô hình nguồn 0,38–0,48, mô hình đích 0,69–0,72; suy giảm 0,24–0,31, khoảng tin cậy không chứa 0 |
| H2 | Xác nhận một phần | Lâm sàng tăng BA 0,107 khi đổi miền và 0,121 khi cùng miền; mức tăng trên ảnh mờ không lớn hơn ảnh nét |
| H3 | Không được ủng hộ | Hiệu mức suy giảm giữa các cặp backbone từ −0,035 đến +0,067, mọi khoảng tin cậy chứa 0 |
| H4 | Xác nhận | Độ bao phủ LAC 0,878 trên HAM10000, 0,630 khi đổi miền; hiệu chuẩn lại 0,885, Mondrian 0,913 |

## Nhật ký

- 2026-12-08: tạo plan trên nhánh `exp/trial-full-pipeline`. Viết xong code bước 1–11, EDA, ADR 0001–0005. Máy cá nhân quá nóng khi trích đặc trưng; chuyển toàn bộ lần chạy sang Kaggle.
- 2026-12-08: lần chạy Kaggle đầu (commit `1018163`) lộ hai lỗi: calibration SVM không có trọng số làm mô hình cuối lệch khỏi mô hình được chọn, và prior shift adjustment dùng sai prior nguồn. Sửa ở commit `e16d7ee`, mở lưới PCA tới 512, TabPFN 4 estimator. Chạy lại (phiên bản 2), điền báo cáo hai bản.
