# 0001. Chia tập theo nhóm và phân tầng theo lớp

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-08
- **Người quyết định:** chờ thành viên nhóm duyệt (AI agent soạn trong bản thử)
- **Liên quan:** [plan](../plans/2026-12-08-hoan-thien-pipeline.md), `scripts/prepare_splits.py`, `configs/prepare_splits.json`

## Bối cảnh

Proposal yêu cầu chia HAM10000 thành train, validation, test theo tổn thương và PAD-UFES-20 thành train, calib, test theo bệnh nhân. Tỷ lệ chưa chốt. PAD-UFES-20 chỉ có 52 ảnh MEL từ 36 bệnh nhân, nên mỗi phần cần có MEL. Tập test PAD-UFES-20 dùng chung cho cả ba thí nghiệm.

## Các lựa chọn

### Lựa chọn 1: chia ngẫu nhiên theo nhóm

- Ưu điểm: đơn giản.
- Nhược điểm: lớp hiếm như MEL có thể rơi gần hết vào một phần.

### Lựa chọn 2: `StratifiedGroupKFold`, lấy lần lượt từng phần

- Ưu điểm: giữ nhóm nguyên vẹn và giữ tỷ lệ lớp gần với toàn bộ dữ liệu.
- Nhược điểm: tỷ lệ mỗi phần chỉ gần đúng vì phải giữ nguyên nhóm.

## Quyết định

Chọn lựa chọn 2, seed 2026. Kết quả chia phụ thuộc phiên bản scikit-learn (cùng seed, bản 1.6.1 trên Kaggle và bản 1.9.1 trên máy cá nhân cho hai cách chia khác nhau); số liệu báo cáo dùng lần chia trên Kaggle.

| Bộ | Nhóm | Phần và tỷ lệ |
| --- | --- | --- |
| HAM10000 | `lesion_id` | train 70%, val 15%, test 15% |
| PAD-UFES-20 | `patient_id` | train 60%, calib 20%, test 20% |

PAD-UFES-20 dành 40% cho calib và test vì E3 cần đủ ảnh hiệu chuẩn cho từng lớp. Kết quả chia trên Kaggle (`runs/kaggle-skinshift-pipeline-v2/runs/prepare_splits-20261208T124351/`): test PAD-UFES-20 có 470 ảnh của 277 bệnh nhân, trong đó 16 ảnh MEL từ 11 bệnh nhân; calib có 464 ảnh, 12 ảnh MEL từ 8 bệnh nhân. Một bệnh nhân có thể có tổn thương thuộc nhiều lớp, nhưng mọi ảnh của bệnh nhân đó vẫn nằm chung một phần.

## Hệ quả

- Không có ảnh của cùng tổn thương hoặc cùng bệnh nhân ở hai phần khác nhau.
- MEL trong test PAD-UFES-20 quá ít để kết luận. Recall MEL chỉ dùng để mô tả.
- Đổi seed hoặc tỷ lệ phải chạy lại toàn bộ pipeline từ `prepare_splits.py`.
