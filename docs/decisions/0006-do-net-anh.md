# 0006. Đo độ nét và ngưỡng ảnh mờ

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-13
- **Người quyết định:** KhangDaoz
- **Liên quan:** [plan chạy toàn bộ pipeline](../plans/2026-12-13-chay-toan-bo-pipeline.md), [ADR 0001](0001-chia-tap.md)

## Bối cảnh

E2 so lợi ích của thông tin lâm sàng trên ảnh nét và ảnh mờ của test PAD-UFES-20. Phân tích lỗi cũng xét hiệu năng theo chất lượng ảnh. PAD-UFES-20 không có nhãn chất lượng ảnh, và ảnh có độ phân giải rất khác nhau giữa các điện thoại.

## Các lựa chọn

### Lựa chọn 1: phương sai Laplacian trên ảnh gốc

- Ưu điểm: đơn giản, phổ biến.
- Nhược điểm: phụ thuộc độ phân giải, nên ảnh lớn và ảnh nhỏ không so được với nhau.

### Lựa chọn 2: phương sai Laplacian sau khi resize về cùng chiều rộng

- Ưu điểm: so được giữa các điện thoại.
- Nhược điểm: resize làm mất một phần chi tiết của ảnh lớn.

## Quyết định

Chọn lựa chọn 2. Độ nét là phương sai của toán tử Laplacian 4 lân cận trên ảnh xám đã resize về rộng 512 điểm ảnh. Ngưỡng là trung vị độ nét trên train PAD-UFES-20, áp dụng cho test để chia hai nhóm nét và mờ. Phân tích lỗi dùng thêm ba nhóm theo tam phân vị, cũng lấy từ train.

## Hệ quả

- Ngưỡng lấy từ train, nên không rò rỉ thông tin của test.
- Tỷ lệ lớp có thể khác nhau giữa nhóm nét và nhóm mờ. Khi so hai nhóm, báo cáo phải nêu kèm phân bố lớp của từng nhóm.

## Tham khảo

- Pech-Pacheco, J. L. et al. (2000). Diatom autofocusing in brightfield microscopy: a comparative study. *ICPR 2000*.
