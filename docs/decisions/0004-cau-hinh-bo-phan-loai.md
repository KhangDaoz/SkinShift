# 0004. Tìm kiếm cấu hình bộ phân loại và mất cân bằng lớp

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-13
- **Người quyết định:** KhangDaoz
- **Liên quan:** [plan chạy toàn bộ pipeline](../plans/2026-12-13-chay-toan-bo-pipeline.md), [ADR 0002](0002-backbone.md), [ADR 0003](0003-truong-lam-sang.md)

## Bối cảnh

Proposal quy định cấu hình gồm backbone, số chiều PCA, bộ phân loại và siêu tham số. Các bộ phân loại kinh điển phải được tinh chỉnh kỹ để làm mốc so sánh công bằng. Cấu hình chỉ được chọn trên miền huấn luyện: theo validation HAM10000 cho mô hình học trên HAM10000, và bằng cross-validation theo bệnh nhân trên train PAD-UFES-20 cho mô hình học trên PAD-UFES-20.

- Proposal ghi PCA 16–128 chiều. Vector ảnh có 768–1.536 chiều với bốn backbone PyTorch ([ADR 0007](0007-bo-derm-foundation.md) bỏ Derm Foundation 6.144 chiều). TabPFN v2.5 nhận tối đa khoảng 2.000 đặc trưng.
- Bộ phân loại gồm LR, KNN, SVM, XGBoost và TabPFN v2.5. XGBoost có khoảng 7 siêu tham số quan trọng, LR chỉ có 1.
- NEV chiếm 68,7% HAM10000, còn MEL chỉ chiếm 2,3% PAD-UFES-20.

## Các lựa chọn

### Lựa chọn 1: lưới cố định nhỏ

- Ưu điểm: rẻ, dễ báo cáo.
- Nhược điểm: giá trị chọn tùy ý, bỏ sót siêu tham số quan trọng như `gamma` của SVM, và số cấu hình khác nhau giữa các bộ phân loại. Bộ nào được thử nhiều hơn thì dễ thắng hơn.

### Lựa chọn 2: grid search đầy đủ

- Ưu điểm: phủ đều không gian tìm kiếm.
- Nhược điểm: số cấu hình tăng theo cấp số nhân với số siêu tham số. Với 7 chiều của XGBoost, grid search không chạy kịp.

### Lựa chọn 3: random search, cùng ngân sách cho mọi bộ phân loại

- Ưu điểm: hiệu quả hơn grid search khi chỉ vài siêu tham số thực sự quan trọng (Bergstra & Bengio, 2012). Ngân sách bằng nhau giữa các bộ phân loại giúp so sánh công bằng.
- Nhược điểm: kết quả phụ thuộc seed lấy mẫu, và không đảm bảo tìm được điểm tối ưu.

### Mất cân bằng lớp: trọng số lớp hoặc lấy mẫu lại

- Trọng số lớp không đổi dữ liệu và rẻ, nhưng KNN không hỗ trợ.
- Lấy mẫu lại dùng được cho mọi bộ phân loại, nhưng nhân bản ảnh cùng tổn thương nên dễ quá khớp.

## Quyết định

Chọn lựa chọn 3.

**Ngân sách.** Mỗi bộ phân loại có 30 lần thử, trên mỗi backbone, mỗi miền và mỗi kiểu đầu vào của E2. Với 30 lần thử độc lập, xác suất có ít nhất một cấu hình rơi vào top 10% không gian tìm kiếm là $1 - 0{,}9^{30} \approx 96\%$.

**Số chiều PCA** là một chiều của không gian tìm kiếm, lấy đều trong 16, 32, 64, 128, 256 và 512. Mỗi số chiều chỉ fit PCA một lần trên phần train của mỗi lần chia rồi dùng lại. Proposal cần sửa câu "16–128 chiều" thành "16–512 chiều".

**Lấy mẫu.** 30 cấu hình của mỗi bộ phân loại được lấy bằng seed cố định và giống nhau cho mọi backbone, miền và kiểu đầu vào. Như vậy khác biệt giữa các backbone không đến từ việc bốc được cấu hình tốt hơn.

| Bộ phân loại | Không gian tìm kiếm |
| --- | --- |
| LR | $C$ log-uniform $[10^{-4}, 10^{2}]$ |
| KNN | $k$ nguyên $[1, 101]$; `weights` ∈ {`uniform`, `distance`}; `metric` ∈ {`euclidean`, `cosine`} |
| SVM RBF | $C$ log-uniform $[10^{-2}, 10^{3}]$; `gamma` log-uniform $[10^{-4}, 10^{1}]$ |
| XGBoost | `learning_rate` log-uniform $[0{,}01; 0{,}3]$; `max_depth` nguyên $[3, 10]$; `min_child_weight` $[1, 10]$; `subsample` và `colsample_bytree` $[0{,}5; 1]$; `reg_lambda` log-uniform $[10^{-3}, 10]$; tối đa 1.000 cây, early stopping sau 50 vòng |
| TabPFN v2.5 | Cấu hình mặc định, chỉ thử ở số chiều PCA tốt nhất của các bộ khác. Không chạy random search, nên không tính vào ngân sách 30 lần thử |

- Early stopping của XGBoost dùng 10% train tách theo nhóm. Validation HAM10000 và fold kiểm tra không được dùng để dừng sớm, để tập chọn cấu hình không lộ vào quá trình huấn luyện.
- Tiêu chí chọn là balanced accuracy. Cross-validation trên train PAD-UFES-20 dùng 5 fold `StratifiedGroupKFold` theo bệnh nhân.

**Mất cân bằng lớp** dùng trọng số, không lấy mẫu lại:

- LR và SVM dùng `class_weight="balanced"`, XGBoost dùng trọng số mẫu tương ứng, TabPFN dùng `balance_probabilities`.
- KNN không có trọng số. Quá trình chọn cấu hình sẽ loại nó nếu kém.
- SVM cuối cùng được bọc trong `CalibratedClassifierCV` có cùng trọng số mẫu, để có xác suất cho Conformal Prediction mà không lệch khỏi mô hình đã chọn.

## Hệ quả

- Tổng khoảng 5.100 lần fit: E1 khoảng 2.900 cho 4 backbone (4 bộ phân loại × 30 lần thử × 6 lần fit, gồm 1 validation HAM10000 và 5 fold PAD-UFES-20, cộng các lần fit TabPFN), E2 khoảng 2.200. XGBoost và TabPFN chạy trên GPU RTX 4090, còn LR, KNN và SVM chạy song song trên 20 luồng CPU. Thời gian thực tế cần đo ở bước smoke, vì không gian tìm kiếm có XGBoost tới 1.000 cây và SVM với $C$ lớn.
- Báo cáo có thêm đường độ nhạy: balanced accuracy theo số chiều PCA và theo siêu tham số chính của mỗi bộ phân loại.
- Nếu cấu hình tốt nhất nằm ở biên không gian tìm kiếm, báo cáo ghi rõ là không gian có thể chưa đủ rộng.
- Prior shift adjustment phải dùng đúng prior nguồn của từng mô hình: prior đều cho mô hình có trọng số, tỷ lệ lớp train cho KNN.

## Tham khảo

- Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. *JMLR*, 13, 281–305.
- Hsu, C.-W., Chang, C.-C., & Lin, C.-J. (2003). A Practical Guide to Support Vector Classification. National Taiwan University.
- Hollmann, N. et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD 2016*.
- Codella, N. et al. (2019). Skin Lesion Analysis Toward Melanoma Detection 2018. arXiv:1902.03368.
