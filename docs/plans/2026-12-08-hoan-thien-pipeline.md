# Hoàn thiện pipeline SkinShift theo proposal

- **Trạng thái:** Đang làm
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

- [ ] 1. Thêm dependency, module đọc dữ liệu và gộp nhãn cho hai bộ
- [ ] 2. `docs/datasets/ham10000.md`, `docs/datasets/pad-ufes-20.md`
- [ ] 3. EDA hai bộ, biểu đồ vào `reports/figures/`
- [ ] 4. `scripts/prepare_splits.py`: gộp nhãn, làm sạch trường lâm sàng, đo độ nét, chia tập theo nhóm
- [ ] 5. ADR: trường lâm sàng, cách chia tập, tiền xử lý ảnh và danh sách backbone
- [ ] 6. `scripts/extract_features.py`: trích đặc trưng cho từng backbone
- [ ] 7. Module đánh giá: chỉ số, bootstrap theo nhóm, conformal prediction, prior shift adjustment; unit test
- [ ] 8. `scripts/train_domain_shift.py`: chọn cấu hình và thí nghiệm E1
- [ ] 9. `scripts/train_clinical.py`: thí nghiệm E2
- [ ] 10. `scripts/evaluate_conformal.py`: thí nghiệm E3
- [ ] 11. `scripts/analyze_errors.py`: confusion matrix, nhóm con, UMAP, bộ phân loại miền, ca sai
- [ ] 12. ADR: mất cân bằng lớp, lưới PCA và siêu tham số, độ nét, conformal prediction
- [ ] 13. Điền báo cáo hai bản, biên dịch bằng `latexmk`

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

## Nhật ký

- 2026-12-08: tạo plan trên nhánh `exp/trial-full-pipeline`. Viết xong code bước 1–11, EDA, ADR 0001–0005. Máy cá nhân quá nóng khi trích đặc trưng; chuyển toàn bộ lần chạy sang Kaggle.
