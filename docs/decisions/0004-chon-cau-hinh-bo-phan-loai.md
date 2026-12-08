# 0004. Lưới cấu hình, mất cân bằng lớp và đầu vào của E1

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-08
- **Người quyết định:** chờ thành viên nhóm duyệt (AI agent soạn trong bản thử)
- **Liên quan:** `configs/train_domain_shift.json`, `src/skinshift/models/`

## Bối cảnh

Proposal chốt: cấu hình gồm backbone, số chiều PCA, bộ phân loại và siêu tham số, chỉ được chọn trên miền huấn luyện. Còn mở: lưới giá trị, ngân sách tinh chỉnh, cách xử lý mất cân bằng lớp (NEV chiếm 69% HAM10000) và trường lâm sàng nào vào E1.

## Quyết định

**Lưới.** PCA 16, 32, 64, 128, 256, 512 chiều, fit trên phần train của mỗi lần chia. Proposal ghi 16–128. Chạy thử cho thấy balanced accuracy trên validation HAM10000 tăng tới biên lưới: EfficientNet-B3 0,562 ở 16 chiều và 0,635 ở 128 chiều; lần chạy Kaggle đầu tiên vẫn chọn 256 chiều cho EfficientNet-B3 và SigLIP 2. Vì vậy lưới mở tới 512 chiều.

| Bộ phân loại | Siêu tham số |
| --- | --- |
| Logistic regression | $C \in \{0{,}01; 0{,}1; 1\}$ |
| KNN (trọng số theo khoảng cách) | $k \in \{5, 15, 31\}$ |
| Gaussian Naive Bayes | mặc định |
| SVM RBF | $C \in \{1, 10\}$ |
| Random Forest (300 cây) | `min_samples_leaf` $\in \{1, 5\}$ |
| XGBoost (300 cây, lr 0,1) | `max_depth` $\in \{4, 6\}$ |
| TabPFN v2.5 | 4 estimator, chỉ thử ở số chiều PCA tốt nhất của các bộ khác |

78 cấu hình cho mỗi backbone và mỗi miền, cộng TabPFN. Chọn theo balanced accuracy: validation HAM10000 cho mô hình học trên HAM10000; trung bình 5 fold `StratifiedGroupKFold` theo bệnh nhân trên train PAD-UFES-20 cho mô hình học trên PAD-UFES-20.

**Mất cân bằng lớp.** Dùng trọng số lớp `balanced` cho LR, SVM, RF và trọng số mẫu cho XGBoost. KNN và Naive Bayes không có trọng số; để nguyên và để quá trình chọn cấu hình loại chúng nếu kém. TabPFN dùng `balance_probabilities`. Không lấy mẫu lại.

**TabPFN.** Dùng checkpoint `tabpfn-v2.5-classifier-v2.5_default.ckpt` từ Hugging Face, 4 estimator, tối đa 10.000 mẫu ngữ cảnh (tức toàn bộ train) vì chạy trên GPU Kaggle. Chạy trên CPU thì nên hạ về 1 estimator và 3.000 mẫu.

**SVM.** Lúc chọn cấu hình dùng SVM có `class_weight` cân bằng, không ước lượng xác suất, để nhanh. Mô hình cuối bọc trong `CalibratedClassifierCV` (Platt, 5 fold) để có xác suất cho Conformal Prediction, với trọng số mẫu cân bằng cho cả SVM lẫn bước calibration. Lần chạy Kaggle đầu tiên calibration không có trọng số: xác suất quay về tần suất của train (69% NEV) và balanced accuracy trên validation của SigLIP 2 rơi từ 0,736 xuống 0,577. Sau khi sửa, chênh lệch giữa lúc chọn và mô hình cuối dưới 0,01 (EfficientNet-B3, PCA 128: 0,631 và 0,629). Unit test `tests/test_classifiers.py` giữ tính chất này.

**Đầu vào E1.** Ảnh và tập trường `common` (tuổi, vị trí) theo ADR 0002, đúng sơ đồ pipeline. E2 tách riêng đóng góp của ảnh và thông tin lâm sàng.

## Hệ quả

- Lưới nhỏ nên tinh chỉnh chưa tối ưu, nhưng đủ để so sánh công bằng: mọi backbone và miền dùng cùng lưới.
- Learning curve vẽ cho cấu hình được chọn của backbone chính, với 10–100% train HAM10000.
