# 0005. Độ nét, Conformal Prediction và prior shift adjustment

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-08
- **Người quyết định:** chờ thành viên nhóm duyệt (AI agent soạn trong bản thử)
- **Liên quan:** `src/skinshift/data/quality.py`, `src/skinshift/evaluation/conformal.py`, `src/skinshift/evaluation/prior_shift.py`

## Bối cảnh

E2 cần chia ảnh nét và ảnh mờ. E3 cần chọn mức $\alpha$ và hàm điểm. E1 cần một công thức prior shift adjustment.

## Quyết định

**Độ nét.** Phương sai của toán tử Laplacian 4 lân cận trên ảnh xám đã resize về rộng 512 điểm ảnh. Resize trước để ảnh từ các điện thoại có độ phân giải khác nhau so sánh được. Ngưỡng là trung vị trên train PAD-UFES-20, chia test thành hai nhóm. Phân tích lỗi dùng thêm ba nhóm theo tam phân vị. EDA cho thấy NEV và MEL mờ hơn các lớp khác, nên khi so hai nhóm phải xét cả tỷ lệ lớp.

**Conformal Prediction.** Split conformal, $\alpha = 0{,}1$ (mục tiêu coverage 90%). Hàm điểm chính LAC, $s(x, y) = 1 - \hat p_y(x)$, cho tập nhỏ nhất. Báo cáo thêm APS (tổng xác suất của các nhãn có xác suất không nhỏ hơn nhãn đúng) vì APS cho coverage theo lớp đều hơn. Ngưỡng là phân vị thứ $\lceil (n+1)(1-\alpha) \rceil / n$ của điểm trên tập hiệu chuẩn. Mondrian CP lấy ngưỡng riêng cho từng lớp; lớp có quá ít mẫu hiệu chuẩn nhận ngưỡng vô cùng, tức luôn nằm trong tập.

**Prior shift adjustment.** Nhân xác suất với $\pi_t(y)/\pi_s(y)$ rồi chuẩn hóa lại (Saerens et al., 2002), với $\pi_t$ là tỷ lệ lớp train PAD-UFES-20, làm trơn cộng 1. $\pi_s$ là prior mà mô hình thực sự dùng: bộ phân loại có cân bằng lớp (LR, SVM, RF, XGBoost, TabPFN) cho xác suất theo prior đều, nên $\pi_s$ đều; KNN và Naive Bayes dùng tỷ lệ lớp train HAM10000. Không ước lượng $\pi_t$ bằng EM vì đã có nhãn train PAD-UFES-20; dùng nhãn này không làm lộ test.

## Hệ quả

- Validation HAM10000 vừa dùng để chọn cấu hình vừa dùng làm tập hiệu chuẩn ở kịch bản S1, S2. Việc chọn cấu hình dựa trên balanced accuracy, không dựa trên điểm conformal, nên ảnh hưởng tới coverage nhỏ nhưng cần nêu trong phần hạn chế.
- Prior shift adjustment giả định $p(x \mid y)$ không đổi giữa hai miền. Giả định này sai khi đổi thiết bị chụp, nên biến thể này chỉ tách được phần suy giảm do tỷ lệ lớp.
- Balanced accuracy là trung bình recall theo lớp, mà recall chỉ phụ thuộc $p(x \mid y)$. Vì vậy, khi so bằng balanced accuracy, phần suy giảm đã gần như không chứa ảnh hưởng của tỷ lệ lớp; điều chỉnh prior chủ yếu đổi accuracy và macro-F1.
