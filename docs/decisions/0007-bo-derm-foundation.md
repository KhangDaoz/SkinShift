# 0007. Bỏ Derm Foundation khỏi lần chạy `results-v2`

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-13
- **Người quyết định:** KhangDaoz
- **Liên quan:** [ADR 0002](0002-backbone.md), [plan chạy toàn bộ pipeline](../plans/2026-12-13-chay-toan-bo-pipeline.md)

## Bối cảnh

[ADR 0002](0002-backbone.md) giữ Derm Foundation làm mốc tham chiếu và cho chạy không giới hạn thời gian. Khi chạy smoke kernel G1 (`khangdaoz/skinshift-features`, version 1) ngày 13/12, Derm Foundation lỗi trên GPU T4:

```text
NotFoundError: The current platform CUDA is not among the platforms required by the module: [CPU]
```

SavedModel của `google/derm-foundation` chứa một `XlaCallModule` chỉ được biên dịch cho CPU, nên không chạy được trên GPU. Trên CPU 4 nhân, mô hình mất khoảng 6 giây cho mỗi ảnh 448×448 (đo trên máy cá nhân với 16 ảnh HAM10000). Hai bộ dữ liệu có 12.056 ảnh, tức khoảng 20 giờ, trong khi hạn nộp là 23h cùng ngày. Proposal quy định không dành quá 1 giờ cho một model bị lỗi và chạy tiếp với các backbone còn lại.

## Các lựa chọn

### Lựa chọn 1: chạy Derm Foundation trên CPU, chia nhiều kernel

- Ưu điểm: giữ đủ năm backbone như proposal.
- Nhược điểm: kể cả chia đều cho 5 kernel CPU vẫn mất khoảng 4 giờ, nằm trên đường găng của G2 và K1. Không kịp hạn nộp.

### Lựa chọn 2: chạy Derm Foundation trên một tập con ảnh

- Ưu điểm: vẫn có một điểm tham chiếu.
- Nhược điểm: không so được với các backbone khác trên cùng train và test, nên con số không dùng được cho E1.

### Lựa chọn 3: bỏ Derm Foundation khỏi lần chạy này

- Ưu điểm: đúng quy tắc cắt phạm vi trong proposal. Không ảnh hưởng H3, vì ADR 0002 đã loại Derm Foundation khỏi kết luận H3 và khỏi việc chọn backbone chính.
- Nhược điểm: mất mốc tham chiếu chuyên ngành da liễu.

## Quyết định

Chọn lựa chọn 3. Lần chạy `results-v2` dùng bốn backbone PyTorch: `efficientnet_b3`, `dinov3_convnext_tiny`, `dinov3_vitb16`, `siglip2_base`. `scripts/extract_derm_foundation.py` vẫn giữ trong repo và được sửa để luôn chạy trên CPU, phòng khi nhóm có thời gian chạy lại sau.

## Hệ quả

- E1 so bốn backbone. H3 và lựa chọn backbone chính không đổi so với ADR 0002.
- Báo cáo ghi trong phần hạn chế rằng Derm Foundation đã được thử, kèm lý do bỏ.
- Nếu chạy lại sau hạn nộp, có thể chia ảnh cho nhiều kernel CPU rồi gộp lại, hoặc tìm bản export của model hỗ trợ GPU.
