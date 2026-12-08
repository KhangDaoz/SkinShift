# SkinShift

## Đề tài: Phân loại tổn thương da khi đổi từ ảnh soi da sang ảnh điện thoại

> **Môn học:** Machine Learning · **Nhóm:** 2 người · **Hạn nộp:** 23h ngày 13/12/2026 · **Môi trường:** Kaggle Notebook, GPU T4 ×2
>
> Đây là bản rút gọn để thống nhất và kiểm chứng hướng đi. Chi tiết triển khai sẽ được ghi trong `docs/plans/` và `docs/decisions/`.

## 1. Vấn đề và giả thuyết

Phần lớn mô hình AI da liễu hiện nay được huấn luyện trên ảnh soi da, vốn được chụp bằng thiết bị chuyên dụng nên đủ sáng, phóng đại và ít nhiễu. Ngoài thực tế, bác sĩ tuyến cơ sở và bệnh nhân thường chỉ có điện thoại, mà ảnh điện thoại thì hay mờ, lệch sáng và lẫn nhiều vùng da, nền xung quanh. Một mô hình học tốt trên ảnh soi da, gọi là miền nguồn, vì thế có thể sai nhiều khi gặp ảnh điện thoại, gọi là miền đích. Đề tài đặt ra câu hỏi: khi đổi thiết bị chụp, mô hình giảm hiệu năng bao nhiêu, giảm nặng nhất ở bệnh nào, và kỹ thuật nào giúp bù lại. Câu hỏi này được tách thành bốn giả thuyết, mỗi giả thuyết gắn với một phép so sánh để kết quả có thể xác nhận hoặc bác bỏ nó. Các phép so sánh này được hiện thực thành năm thí nghiệm ở mục 4.

| Mã | Giả thuyết | Kiểm chứng bằng |
| --- | --- | --- |
| H1 | Mô hình học trên ảnh soi da giảm mạnh trên ảnh điện thoại, nặng nhất ở ung thư hắc tố MEL. | So sánh kết quả khi huấn luyện và kiểm thử trên cùng một bộ với kết quả khi huấn luyện trên ảnh soi da rồi kiểm thử trên ảnh điện thoại, xem riêng tỷ lệ phát hiện MEL. |
| H2 | Thông tin lâm sàng như tuổi, giới, vị trí tổn thương giúp mô hình, nhất là khi ảnh kém chất lượng. | So sánh mô hình chỉ dùng ảnh với mô hình dùng ảnh và lâm sàng, tách nhóm ảnh nét và ảnh mờ. |
| H3 | Độ bền của đặc trưng khi đổi thiết bị chụp phụ thuộc chủ yếu vào cách học (có nhãn, không nhãn, ảnh và chữ, chuyên ngành da liễu) hơn là vào kiến trúc (CNN hay ViT). | So sánh mức suy giảm khi đổi miền giữa các backbone, mỗi cặp chỉ khác nhau một yếu tố: EfficientNet với DINOv3 ConvNeXt (cách học), DINOv3 ConvNeXt với DINOv3 ViT (kiến trúc), và SigLIP 2 (học từ ảnh và chữ). Derm Foundation chỉ làm mốc tham chiếu, không dùng để kết luận H3. |
| H4 | Conformal Prediction giữ cam kết độ tin cậy khi cùng miền, mất cam kết khi đổi miền, và khôi phục được nếu hiệu chuẩn lại bằng ít ảnh điện thoại. | Đo độ bao phủ thực tế khi hiệu chuẩn và kiểm thử cùng miền, khi khác miền, và sau khi hiệu chuẩn lại. |

## 2. Dữ liệu

Đề tài dùng hai bộ dữ liệu công khai, mỗi bộ đóng vai một miền.

| | HAM10000 — miền nguồn | PAD-UFES-20 — miền đích |
| --- | --- | --- |
| Loại ảnh | Ảnh soi da | Ảnh điện thoại |
| Quy mô | 10.015 ảnh | 2.298 ảnh từ 1.373 bệnh nhân |
| Thông tin lâm sàng | Tuổi, giới, vị trí | Khoảng 21 trường: tông da Fitzpatrick, đường kính, ngứa, chảy máu, tiền sử ung thư..., thiếu nhiều |
| Phân bố bệnh | Khoảng 67% là nốt ruồi | Chủ yếu AK và BCC, MEL chỉ khoảng 50 ảnh |
| Nguồn | Tschandl et al., 2018 | Pacheco et al., 2020 |
| Giấy phép | CC BY-NC 4.0, chỉ dùng phi thương mại | Cần kiểm tra trên trang Mendeley |

Hai bộ đặt tên bệnh khác nhau nên được gộp về năm lớp chung. Hai lớp `df` và `vasc` của HAM10000 bị loại vì PAD-UFES-20 không có.

| Lớp chung | Ý nghĩa | HAM10000 | PAD-UFES-20 |
| --- | --- | --- | --- |
| AK/SCC | Dày sừng quang hóa và ung thư tế bào vảy | akiec | ACK, SCC |
| BCC | Ung thư tế bào đáy | bcc | BCC |
| BKL/SEK | Dày sừng lành tính | bkl | SEK |
| MEL | Ung thư hắc tố | mel | MEL |
| NEV | Nốt ruồi | nv | NEV |

Bảng so sánh cho thấy hai bộ khác nhau không chỉ ở chất lượng ảnh mà còn ở tỷ lệ các bệnh, nên khi mô hình giảm hiệu năng, phần phân tích phải tách được bao nhiêu là do ảnh và bao nhiêu là do tỷ lệ bệnh thay đổi. Ngoài ra, một tổn thương hay một bệnh nhân có thể có nhiều ảnh. Nếu ảnh của cùng một người rơi vào cả tập train lẫn tập test, mô hình sẽ được chấm điểm cao hơn thực tế, vì vậy khi chia tập, mọi ảnh của cùng một tổn thương trong HAM10000 hoặc cùng một bệnh nhân trong PAD-UFES-20 luôn nằm chung một phía.

## 3. Phương pháp

```text
Ảnh ──► Backbone giữ nguyên ──► Vector đặc trưng ──► PCA ──┐
                                                           ├──► Ghép ──► Bộ phân loại ──► Conformal Prediction
Thông tin lâm sàng ──► Làm sạch, mã hóa, điền thiếu ───────┘
```

Đề tài không huấn luyện lại mạng xử lý ảnh. Một backbone đã huấn luyện sẵn được giữ nguyên và chỉ dùng để biến mỗi ảnh thành một vector đặc trưng. Vector này được PCA giảm chiều, ghép với thông tin lâm sàng thành một dòng dữ liệu bảng rồi đưa vào bộ phân loại, và cuối cùng Conformal Prediction biến xác suất đầu ra thành một tập chẩn đoán. Nhờ GPU chỉ cần dùng một lần để trích đặc trưng, nhóm tiết kiệm được quota Kaggle, còn mọi thí nghiệm sau đó chạy trên CPU trong vài phút nên có thể thử nhiều cấu hình.

| Thành phần | Vai trò trong đề tài |
| --- | --- |
| EfficientNet-B3 | CNN học có nhãn trên ImageNet, đại diện cho transfer learning đã học trong môn. |
| DINOv3 ConvNeXt | CNN học không nhãn. So với EfficientNet chỉ khác cách học. |
| DINOv3 ViT-B/16 | ViT học không nhãn. So với DINOv3 ConvNeXt chỉ khác kiến trúc. |
| SigLIP 2 | Học từ cặp ảnh và chữ. Thêm kiểu học thứ ba và cho phép phân loại zero-shot bằng câu mô tả. |
| Derm Foundation | Model chuyên ảnh da liễu của Google (BiT-M ResNet101x3, vector 6144 chiều, ảnh vào 448×448). Đã được huấn luyện trên ảnh da từ nhiều loại thiết bị, kể cả điện thoại và máy soi da, cùng "một số ảnh công khai" không nêu tên, nên không loại trừ được việc đã thấy HAM10000 hoặc PAD-UFES-20. Vì vậy chỉ dùng làm mốc tham chiếu, kèm ghi chú rủi ro rò rỉ. |
| PCA | Giảm vector ảnh từ hàng trăm đến hàng nghìn chiều xuống 16–128 chiều, để phần ảnh không lấn át vài cột lâm sàng và để vừa giới hạn đầu vào của TabPFN. |
| LR, KNN, Naive Bayes, SVM, Random Forest, XGBoost | Bộ phân loại kinh điển, được tinh chỉnh kỹ để làm mốc so sánh công bằng. KNN và Gaussian Naive Bayes chạy trên vector PCA nên gần như không tốn thêm thời gian. |
| TabPFN v2.5 | Foundation model cho dữ liệu bảng. Mô hình đọc dữ liệu train như một ngữ cảnh rồi dự đoán ngay, không cần huấn luyện lại, nên thêm ảnh mới chỉ là thêm vào ngữ cảnh. Bản v2.5 nhận ngữ cảnh lớn hơn v2 nên dùng được toàn bộ HAM10000 sau khi lọc lớp. |
| Conformal Prediction | Trả về tập nhãn, ví dụ {BCC, AK/SCC}, kèm cam kết chứa bệnh thật với xác suất chọn trước như 90%. Tập từ hai nhãn trở lên là tín hiệu nên chuyển ca cho bác sĩ. Cam kết chỉ đúng khi dữ liệu hiệu chuẩn và dữ liệu thật cùng phân phối. |

Với các thành phần trên, đề tài đáp ứng yêu cầu môn học ở cả hai phía: transfer learning, PCA, các bộ phân loại kinh điển, cross-validation, tinh chỉnh siêu tham số, chọn ngưỡng quyết định và learning curve là kiến thức đã học, còn DINOv3, SigLIP 2, Derm Foundation, TabPFN v2.5 và Conformal Prediction là phần kiến thức mới.

## 4. Thí nghiệm và đánh giá

| Mã | Tên | Cách làm | Trả lời |
| --- | --- | --- | --- |
| E1 | Cùng miền | Huấn luyện và kiểm thử trong cùng một bộ bằng cross-validation. Cho mức hiệu năng tốt nhất có thể đạt, và trên PAD-UFES-20 thử được đủ 21 trường lâm sàng. | Mốc cho H1, H3; kiểm tra H2 |
| E2 | Đổi miền | Huấn luyện trên HAM10000, kiểm thử trên PAD-UFES-20, chỉ dùng tuổi, giới và vị trí vì đây là các trường hai bộ có chung. | H1, H3 |
| E3 | Ablation | Lần lượt bật tắt từng thành phần: chỉ ảnh, chỉ lâm sàng, cả hai; năm backbone; nhiều mức PCA; các bộ phân loại. | H2, H3 |
| E4 | Thích ứng ít mẫu | Thêm 0, 5, 10, 25, 50 ảnh PAD-UFES-20 mỗi lớp, so sánh TabPFN với XGBoost huấn luyện lại trên cùng dữ liệu, kèm mốc zero-shot của SigLIP 2 không dùng ảnh PAD nào. Kết quả trình bày dưới dạng learning curve. | Mô hình nào thích ứng nhanh hơn với miền mới |
| E5 | Conformal Prediction | Chạy ở ba kịch bản: hiệu chuẩn và kiểm thử cùng trên HAM10000; hiệu chuẩn trên HAM10000 nhưng kiểm thử trên PAD-UFES-20; hiệu chuẩn lại bằng vài chục ảnh PAD-UFES-20 theo từng lớp, gọi là Mondrian CP. | H4 |

Vì dữ liệu mất cân bằng mạnh, accuracy thông thường dễ gây hiểu lầm: chỉ đoán "nốt ruồi" cũng đạt khoảng 67% trên HAM10000. Nhóm dùng balanced accuracy và macro-F1 để mọi lớp được tính đều, trong đó quan trọng nhất là recall của lớp MEL, vì bỏ sót ung thư hắc tố là lỗi nguy hiểm nhất. Ngưỡng quyết định cho MEL được chọn trên tập validation: tối đa precision với ràng buộc recall MEL tối thiểu, rồi giữ cố định khi đánh giá trên test. Bên cạnh đó, ECE đo xem xác suất mô hình đưa ra có khớp tỷ lệ đúng thật không, còn với Conformal Prediction thì theo dõi độ bao phủ thực tế và kích thước trung bình của tập dự đoán. Do lớp MEL ở PAD-UFES-20 chỉ có khoảng 50 ảnh, mọi chỉ số chính đều kèm khoảng tin cậy 95% tính bằng bootstrap.

Phần phân tích lỗi đi từ tổng quát đến chi tiết. Confusion matrix của hai miền được đặt cạnh nhau để thấy cặp bệnh nào bị nhầm nhiều hơn khi đổi thiết bị, còn UMAP chiếu vector đặc trưng xuống mặt phẳng để xem hai miền tách nhau đến đâu với mỗi backbone, qua đó cho bằng chứng trực quan về H3. Tiếp theo, nhóm đo độ nét và độ sáng từng ảnh để xem ảnh mờ có sai nhiều hơn không và thông tin lâm sàng bù được bao nhiêu, đồng thời lấy mẫu lại PAD-UFES-20 theo tỷ lệ bệnh của HAM10000 để tách phần suy giảm do ảnh khỏi phần do tỷ lệ bệnh. Cuối cùng là hiệu năng theo tông da Fitzpatrick, kèm lưu ý cỡ mẫu nhỏ, và 8 đến 12 ca sai tiêu biểu trình bày cùng Grad-CAM để thấy mô hình đang chú ý vào vùng nào của ảnh.

## 5. Rủi ro, phạm vi và tiến độ

| Rủi ro | Cách xử lý |
| --- | --- |
| Lớp MEL ở PAD-UFES-20 chỉ khoảng 50 ảnh | Báo cáo khoảng tin cậy, không kết luận mạnh từ một con số |
| `akiec` không tương đương hoàn toàn ACK và SCC | Ghi rõ trong phần hạn chế |
| Khoảng 42% ca ở PAD-UFES-20 không sinh thiết, nhãn có thể sai | Xem xét khi phân tích các ca mọi mô hình đều sai |
| Derm Foundation có thể đã thấy ảnh HAM10000 hoặc PAD-UFES-20 khi huấn luyện (model card chỉ ghi "additional public images") | Không dùng để kết luận H3; trình bày như mốc tham chiếu và nêu rõ rủi ro trong mục Hạn chế |
| Một backbone lỗi quyền truy cập hoặc phiên bản thư viện | Không dành quá 1 giờ cho một model; bỏ qua và chạy với các backbone còn lại |
| Không kịp tiến độ | Mốc kiểm tra khi pipeline chạy hết từ đầu đến cuối; nếu trễ thì cắt E4 hoặc Grad-CAM, hoặc đổi đề tài |

Để kịp hạn nộp, đề tài không fine-tune toàn bộ CNN, không thử các kỹ thuật thích ứng miền lúc chạy và không thêm bộ dữ liệu thứ ba.

| Việc chính | Ước lượng |
| --- | --- |
| Tải dữ liệu, EDA, gộp nhãn, chia tập, trích đặc trưng ảnh | 2 ngày |
| Mốc kiểm tra: pipeline chạy hết từ đầu đến cuối | 1 ngày |
| Bộ phân loại, TabPFN, các thí nghiệm E1–E4 | 2 ngày |
| Thí nghiệm Conformal Prediction E5, phân tích lỗi | 2 ngày |
| Viết báo cáo, làm slide, đọc chéo | 3 ngày |

## 6. Tài liệu tham khảo chính

- Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.
- Pacheco, A. G. C. et al. (2020). PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones. *Data in Brief*, 32, 106221.
- Hollmann, N. et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*.
- Siméoni, O. et al. (2025). DINOv3. Meta AI.
- Tschannen, M. et al. (2025). SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. Google DeepMind.
- Google Health AI Developer Foundations. Derm Foundation (model card trên Hugging Face).
- Prior Labs (2025). TabPFN v2.5 (báo cáo kỹ thuật).
- Angelopoulos, A. N., & Bates, S. (2021). A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. arXiv:2107.07511.
- Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *ICML 2019*.
