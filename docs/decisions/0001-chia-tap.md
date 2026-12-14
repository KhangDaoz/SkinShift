# 0001. Chia tập theo nhóm và phân tầng theo lớp

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-13
- **Người quyết định:** KhangDaoz
- **Liên quan:** [plan chạy toàn bộ pipeline](../plans/2026-12-13-chay-toan-bo-pipeline.md)

## Bối cảnh

Proposal yêu cầu chia HAM10000 thành train, validation, test theo tổn thương và PAD-UFES-20 thành train, calib, test theo bệnh nhân. Mọi ảnh của cùng một nhóm phải nằm chung một phần. Tỷ lệ chia chưa chốt.

- HAM10000 có 9.758 ảnh của 7.299 tổn thương sau khi loại `vasc` và `df`. Metadata không có mã bệnh nhân.
- PAD-UFES-20 có 2.298 ảnh của 1.373 bệnh nhân. `lesion_id` trùng giữa nhiều bệnh nhân, nên không dùng được làm nhóm.
- PAD-UFES-20 chỉ có 52 ảnh MEL của 36 bệnh nhân. E3 cần đủ ảnh hiệu chuẩn cho từng lớp, kể cả MEL.

## Các lựa chọn

### Lựa chọn 1: chia ngẫu nhiên theo nhóm

- Ưu điểm: đơn giản.
- Nhược điểm: lớp hiếm như MEL có thể dồn gần hết vào một phần.

### Lựa chọn 2: `StratifiedGroupKFold`, 70/15/15 cho cả hai bộ

- Ưu điểm: giữ nhóm nguyên vẹn, tỷ lệ lớp gần với toàn bộ dữ liệu, PAD-UFES-20 có nhiều ảnh train hơn.
- Nhược điểm: calib và test của PAD-UFES-20 mỗi phần chỉ còn khoảng 5 bệnh nhân MEL.

### Lựa chọn 3: `StratifiedGroupKFold`, 70/15/15 cho HAM10000 và 60/20/20 cho PAD-UFES-20

- Ưu điểm: giữ nhóm nguyên vẹn, calib và test của PAD-UFES-20 mỗi phần có khoảng 7 bệnh nhân MEL.
- Nhược điểm: train PAD-UFES-20 ít hơn, nên mô hình mốc học trên PAD-UFES-20 có thể yếu hơn một chút.

## Quyết định

Chọn lựa chọn 3, seed 2026.

| Bộ | Nhóm | Phần và tỷ lệ |
| --- | --- | --- |
| HAM10000 | `lesion_id` | train 70%, val 15%, test 15% |
| PAD-UFES-20 | `patient_id` | train 60%, calib 20%, test 20% |

Tỷ lệ đạt được bằng cách chia 20 fold rồi gom fold vào từng phần. File chia tập giữ cột nhãn gốc (`dx`, `diagnostic`) để phân tích lỗi tách được ACK và SCC trong lớp AK/SCC.

## Hệ quả

- Không có ảnh của cùng tổn thương (HAM10000) hoặc cùng bệnh nhân (PAD-UFES-20) ở hai phần khác nhau.
- Một bệnh nhân HAM10000 có nhiều tổn thương vẫn có thể có ảnh ở cả train và test. Ghi vào phần hạn chế.
- Kết quả chia phụ thuộc phiên bản scikit-learn. Mọi số liệu báo cáo dùng một file chia tập duy nhất do `scripts/prepare_splits.py` sinh ra, không chia lại ở bước sau. Hash của file được ghi vào `run.json` của mọi bước dùng nó.
- MEL trong test PAD-UFES-20 quá ít để kết luận. Recall MEL chỉ dùng để mô tả.
- Đổi seed hoặc tỷ lệ thì phải chạy lại toàn bộ pipeline.

## Tham khảo

- scikit-learn, `StratifiedGroupKFold`: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
- Tschandl, P. et al. (2018). The HAM10000 dataset. *Scientific Data*, 5, 180161.
- Pacheco, A. G. C. et al. (2020). PAD-UFES-20. *Data in Brief*, 32, 106221.
