# 0005. Conformal Prediction và prior shift adjustment

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-13
- **Người quyết định:** KhangDaoz
- **Liên quan:** [plan chạy toàn bộ pipeline](../plans/2026-12-13-chay-toan-bo-pipeline.md), [ADR 0004](0004-cau-hinh-bo-phan-loai.md)

## Bối cảnh

E3 kiểm tra coverage của Conformal Prediction khi đổi miền, qua bốn kịch bản: hiệu chuẩn trên validation HAM10000 và kiểm thử trên test HAM10000; hiệu chuẩn trên validation HAM10000 và kiểm thử trên test PAD-UFES-20; hiệu chuẩn lại trên calib PAD-UFES-20; và Mondrian CP trên calib PAD-UFES-20. Cần chọn mức $\alpha$, hàm điểm và cách xử lý lớp có ít mẫu hiệu chuẩn. E1 cần một công thức prior shift adjustment.

## Các lựa chọn

### Lựa chọn 1: chỉ LAC

- Ưu điểm: tập dự đoán nhỏ nhất, ít bảng trong báo cáo.
- Nhược điểm: coverage theo lớp không đều, lớp hiếm thường bị thiếu coverage.

### Lựa chọn 2: LAC là hàm điểm chính, báo cáo thêm APS

- Ưu điểm: thấy được đánh đổi giữa kích thước tập và coverage theo lớp.
- Nhược điểm: thêm một bảng kết quả.

## Quyết định

Chọn lựa chọn 2.

- Split conformal với $\alpha = 0{,}1$, tức coverage mục tiêu 90%. Báo cáo thêm đường coverage theo $\alpha \in \{0{,}05; 0{,}1; \dots; 0{,}3\}$.
- LAC: $s(x, y) = 1 - \hat p_y(x)$. APS: tổng xác suất của các nhãn có xác suất không nhỏ hơn nhãn đúng.
- Ngưỡng là phân vị mức $\lceil (n+1)(1-\alpha) \rceil / n$ của điểm trên tập hiệu chuẩn.
- Mondrian CP lấy ngưỡng riêng cho từng lớp. Lớp có quá ít mẫu hiệu chuẩn nhận ngưỡng vô cùng, tức luôn nằm trong tập dự đoán.
- Prior shift adjustment nhân xác suất với $\pi_t(y)/\pi_s(y)$ rồi chuẩn hóa lại. $\pi_t$ là tỷ lệ lớp train PAD-UFES-20, làm trơn cộng 1. $\pi_s$ là prior mà mô hình thực sự dùng, theo [ADR 0004](0004-cau-hinh-bo-phan-loai.md).

## Hệ quả

- Validation HAM10000 vừa dùng để chọn cấu hình vừa làm tập hiệu chuẩn ở hai kịch bản đầu. Việc chọn dựa trên balanced accuracy, không dựa trên điểm conformal, nhưng vẫn cần nêu trong phần hạn chế.
- Prior shift adjustment giả định $p(x \mid y)$ không đổi giữa hai miền. Giả định này sai khi đổi thiết bị chụp, nên biến thể này chỉ tách được phần suy giảm do tỷ lệ lớp.
- Balanced accuracy chỉ phụ thuộc recall từng lớp, nên gần như không đổi khi điều chỉnh prior. Điều chỉnh prior chủ yếu đổi accuracy và macro-F1.

## Tham khảo

- Angelopoulos, A. N., & Bates, S. (2021). A Gentle Introduction to Conformal Prediction. arXiv:2107.07511.
- Sadinle, M., Lei, J., & Wasserman, L. (2019). Least Ambiguous Set-Valued Classifiers With Bounded Error Levels. *JASA*, 114(525).
- Romano, Y., Sesia, M., & Candès, E. (2020). Classification with Valid and Adaptive Coverage. *NeurIPS 2020*.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the Outputs of a Classifier to New a Priori Probabilities. *Neural Computation*, 14(1).
