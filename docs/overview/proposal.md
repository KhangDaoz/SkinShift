# SkinShift

## Đề tài: Phân loại tổn thương da khi đổi từ ảnh soi da sang ảnh điện thoại

> **Môn học:** Machine Learning · **Nhóm:** 2 người · **Hạn nộp:** 23h ngày 13/12/2026 · **Môi trường:** Kaggle Notebook, GPU T4 ×2
>
> **Lưu ý:** Đây là bản đề xuất đầu tiên, dùng để thống nhất và kiểm chứng hướng đi. Mọi phần vẫn có thể thay đổi khi có lý do cụ thể. Mỗi quyết định thay đổi phải ghi thành ADR trong `docs/decisions/`, nêu lý do và bằng chứng, và chỉ có hiệu lực khi một thành viên nhóm duyệt ADR. Chi tiết triển khai ghi trong `docs/plans/` và `docs/decisions/`.

## 1. Vấn đề và giả thuyết

Phần lớn mô hình AI da liễu hiện nay được huấn luyện trên ảnh soi da, vốn được chụp bằng thiết bị chuyên dụng nên đủ sáng, phóng đại và ít nhiễu. Ngoài thực tế, bác sĩ tuyến cơ sở và bệnh nhân thường chỉ có điện thoại, mà ảnh điện thoại thì hay mờ, lệch sáng và lẫn nhiều vùng da, nền xung quanh. Một mô hình học tốt trên ảnh soi da, gọi là miền nguồn, vì thế có thể sai nhiều khi gặp ảnh điện thoại, gọi là miền đích. Đề tài đặt ra câu hỏi: khi đổi thiết bị chụp, mô hình giảm hiệu năng bao nhiêu, giảm nặng nhất ở bệnh nào, và kỹ thuật nào giúp bù lại. Câu hỏi này được tách thành bốn giả thuyết, mỗi giả thuyết gắn với một phép so sánh để kết quả có thể xác nhận hoặc bác bỏ nó. Các phép so sánh này được hiện thực thành ba thí nghiệm ở mục 4.

| Mã | Giả thuyết | Kiểm chứng bằng |
| --- | --- | --- |
| H1 | Mô hình học trên ảnh soi da giảm hiệu năng khi kiểm thử trên ảnh điện thoại. | So kết quả trên ảnh điện thoại của mô hình học từ ảnh soi da với mô hình học từ chính ảnh điện thoại, tính chung và theo từng bệnh. |
| H2 | Thông tin lâm sàng giúp mô hình phân loại tốt hơn, nhất là khi ảnh kém chất lượng. | So mô hình có và không có thông tin lâm sàng, xét riêng ảnh nét và ảnh mờ. |
| H3 | Lựa chọn backbone ảnh hưởng đến mức giảm hiệu năng khi đổi thiết bị chụp. | So mức giảm hiệu năng giữa các backbone. Các backbone khác nhau ở nhiều yếu tố cùng lúc, nên kết luận về nguyên nhân phải nêu rõ giới hạn này. |
| H4 | Mức độ tin cậy mà mô hình cam kết trên ảnh soi da không còn đúng khi chuyển sang ảnh điện thoại. | Đo tỷ lệ tập dự đoán chứa đúng bệnh trên ảnh soi da, trên ảnh điện thoại, và sau khi hiệu chuẩn lại bằng một ít ảnh điện thoại. |

## 2. Dữ liệu

Đề tài dùng hai bộ dữ liệu công khai, mỗi bộ đóng vai một miền.

| | HAM10000 — miền nguồn | PAD-UFES-20 — miền đích |
| --- | --- | --- |
| Loại ảnh | Ảnh soi da | Ảnh điện thoại |
| Quy mô | 10.015 ảnh | 2.298 ảnh từ 1.373 bệnh nhân |
| Thông tin lâm sàng | Tuổi, giới, vị trí | Khoảng 21 trường: tông da Fitzpatrick, đường kính, ngứa, chảy máu, tiền sử ung thư..., thiếu nhiều |
| Phân bố bệnh | Khoảng 67% là nốt ruồi | Chủ yếu AK và BCC, MEL chỉ khoảng 50 ảnh |
| Nguồn | Tschandl et al., 2018 | Pacheco et al., 2020 |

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

Đề tài không huấn luyện lại mạng xử lý ảnh. Một backbone đã huấn luyện sẵn được giữ nguyên và chỉ dùng để biến mỗi ảnh thành một vector đặc trưng. Vector này được PCA giảm chiều, ghép với thông tin lâm sàng thành một dòng dữ liệu bảng rồi đưa vào bộ phân loại, và cuối cùng Conformal Prediction biến xác suất đầu ra thành một tập chẩn đoán. GPU chỉ cần dùng một lần để trích đặc trưng, và việc này chạy trên một GPU, nên nhóm tiết kiệm được quota Kaggle. Sau đó các bộ phân loại kinh điển chạy trên CPU trong vài phút nên có thể thử nhiều cấu hình. TabPFN cần GPU.

| Thành phần | Vai trò trong đề tài |
| --- | --- |
| EfficientNet-B3 | CNN học có nhãn trên ImageNet. |
| DINOv3 ConvNeXt | CNN học không nhãn trên tập ảnh lớn hơn ImageNet nhiều lần. |
| DINOv3 ViT-B/16 | ViT học không nhãn, cùng dữ liệu với DINOv3 ConvNeXt. |
| SigLIP 2 | Học từ cặp ảnh và chữ, thêm kiểu học thứ ba. |
| Derm Foundation | Model chuyên ảnh da liễu của Google (BiT-M ResNet101x3, vector 6144 chiều, ảnh vào 448×448). Đã được huấn luyện trên ảnh da từ nhiều loại thiết bị, kể cả điện thoại và máy soi da, cùng "một số ảnh công khai" không nêu tên, nên không loại trừ được việc đã thấy HAM10000 hoặc PAD-UFES-20. Vì vậy chỉ dùng làm mốc tham chiếu, kèm ghi chú rủi ro rò rỉ. |
| PCA | Giảm vector ảnh từ hàng trăm đến hàng nghìn chiều xuống 16–128 chiều, để phần ảnh không lấn át vài cột lâm sàng và để vừa giới hạn đầu vào của TabPFN. |
| LR, KNN, Naive Bayes, SVM, Random Forest, XGBoost | Bộ phân loại đã học trong môn, được tinh chỉnh kỹ để làm mốc so sánh công bằng. KNN hợp với vector đặc trưng ảnh vì phân loại theo các ảnh gần nhất. KNN và Gaussian Naive Bayes chạy trên vector PCA nên gần như không tốn thêm thời gian. |
| TabPFN v2.5 | Foundation model cho dữ liệu bảng. Mô hình đọc dữ liệu train như một ngữ cảnh rồi dự đoán ngay, không cần huấn luyện lại. Bản v2.5 là bản mới nhất, được thiết kế cho tới khoảng 50.000 mẫu và 2.000 đặc trưng. |
| Conformal Prediction | Trả về tập nhãn, ví dụ {BCC, AK/SCC}, kèm cam kết chứa bệnh thật với xác suất chọn trước như 90%. Tập từ hai nhãn trở lên là tín hiệu nên chuyển ca cho bác sĩ. Cam kết chỉ đúng khi dữ liệu hiệu chuẩn và dữ liệu thật cùng phân phối. |

Với các thành phần trên, đề tài đáp ứng yêu cầu môn học ở cả hai phía: sáu bộ phân loại kinh điển, cross-validation, tinh chỉnh siêu tham số, learning curve và các chỉ số đánh giá là kiến thức đã học, còn transfer learning, PCA, DINOv3, SigLIP 2, Derm Foundation, TabPFN v2.5 và Conformal Prediction là phần kiến thức mới.

## 4. Thí nghiệm và đánh giá

Ba thí nghiệm dùng chung một cách chia dữ liệu. HAM10000 được chia thành train, validation và test theo tổn thương. PAD-UFES-20 được chia thành train, calib và test theo bệnh nhân. Tập test của PAD-UFES-20 được giữ cố định và dùng chung cho cả ba thí nghiệm. Tỷ lệ chia được chốt sau bước EDA.

Cấu hình của mỗi mô hình chỉ được chọn trên dữ liệu của miền huấn luyện. Mô hình học trên HAM10000 được chọn theo tập validation của HAM10000, nên không thấy ảnh điện thoại nào trước khi được chấm điểm. Mô hình học trên PAD-UFES-20 được chọn bằng cross-validation trên tập train của PAD-UFES-20. Ở bước chọn cấu hình, mỗi backbone được thử với sáu bộ phân loại kinh điển, TabPFN và nhiều mức PCA, rồi tổ hợp tốt nhất được dùng trong các thí nghiệm. Với tổ hợp được chọn ở mỗi miền, nhóm vẽ learning curve, tức hiệu năng theo số mẫu train, để xem mô hình còn thiếu dữ liệu hay đã bão hòa. Bước này là tinh chỉnh mô hình, không phải phép kiểm chứng giả thuyết.

| Mã | Tên | Cách làm | Giả thuyết |
| --- | --- | --- | --- |
| E1 | Đổi miền và so sánh backbone | Với mỗi backbone, huấn luyện trên HAM10000 rồi kiểm thử trên tập test PAD-UFES-20. Mốc so sánh chính là mô hình huấn luyện trên tập train PAD-UFES-20 với cùng đặc trưng: ảnh cùng tuổi, giới và vị trí. Mức suy giảm là hiệu của hai kết quả trên cùng tập test, tính chung và theo từng lớp. Kết quả khi huấn luyện và kiểm thử cùng trên HAM10000 chỉ dùng để tham khảo. Thêm một biến thể điều chỉnh xác suất theo tỷ lệ bệnh của tập train PAD-UFES-20, để tách phần suy giảm do tỷ lệ bệnh khỏi phần do ảnh. | H1, H3 |
| E2 | Thông tin lâm sàng | Dùng một backbone chính, chọn theo validation HAM10000. So sánh ba kiểu đầu vào: chỉ ảnh, chỉ lâm sàng, ảnh và lâm sàng. Chạy ở hai bối cảnh: đổi miền với ba trường chung, và cùng miền PAD-UFES-20 với các trường riêng được chọn sau EDA. Tập test được chia theo độ nét, với ngưỡng lấy từ tập train, để xem thông tin lâm sàng có giúp nhiều hơn ở ảnh mờ không. | H2 |
| E3 | Conformal Prediction | Dùng mô hình huấn luyện trên HAM10000 với backbone chính. Chạy bốn kịch bản: hiệu chuẩn trên validation HAM10000 và kiểm thử trên HAM10000; hiệu chuẩn như trên nhưng kiểm thử trên PAD-UFES-20; hiệu chuẩn lại bằng tập calib PAD-UFES-20; hiệu chuẩn lại bằng tập calib PAD-UFES-20 theo từng lớp, gọi là Mondrian CP. | H4 |

Vì dữ liệu mất cân bằng mạnh, accuracy thông thường dễ gây hiểu lầm: chỉ đoán "nốt ruồi" cũng đạt khoảng 67% trên HAM10000. Nhóm dùng balanced accuracy và macro-F1 để mọi lớp được tính đều, và theo dõi riêng recall của lớp MEL vì bỏ sót ung thư hắc tố là lỗi nguy hiểm nhất. Chỉ số chính dùng để chọn mô hình được chốt trước khi chạy thí nghiệm. Tập test chỉ dùng để báo cáo kết quả. ECE đo xem xác suất mô hình đưa ra có khớp tỷ lệ đúng thật không. Với Conformal Prediction, nhóm theo dõi độ bao phủ thực tế, chung và theo từng lớp, cùng kích thước trung bình của tập dự đoán. Mọi chỉ số chính kèm khoảng tin cậy 95% tính bằng bootstrap theo bệnh nhân, vì một bệnh nhân có thể có nhiều ảnh. Khi so hai mô hình trên cùng tập test, khoảng tin cậy được tính cho hiệu số giữa chúng.

Phân tích lỗi chỉ giữ những phần giúp kiểm chứng giả thuyết. Confusion matrix của hai mô hình trong E1 được đặt cạnh nhau để thấy cặp bệnh nào bị nhầm nhiều hơn khi đổi thiết bị (H1). Với mỗi backbone, UMAP chiếu vector đặc trưng xuống mặt phẳng để xem hai miền tách nhau đến đâu, kèm một bộ phân loại đoán ảnh thuộc miền nào để đo mức tách bằng số (H3). Độ nét và độ sáng của từng ảnh được đối chiếu với tỷ lệ dự đoán sai (H2). Cuối cùng là hiệu năng theo tông da Fitzpatrick và một số ca sai tiêu biểu, kèm lưu ý cỡ mẫu nhỏ. Hình minh họa vùng ảnh mô hình dựa vào chỉ làm khi còn thời gian.

## 5. Rủi ro, phạm vi và tiến độ

| Rủi ro | Cách xử lý |
| --- | --- |
| Lớp MEL ở PAD-UFES-20 chỉ khoảng 50 ảnh | Báo cáo khoảng tin cậy, không kết luận mạnh từ một con số |
| `akiec` không tương đương hoàn toàn ACK và SCC | Ghi rõ trong phần hạn chế |
| Nhiều trường lâm sàng của PAD-UFES-20 chỉ thiếu ở ACK, NEV và SEK, nên mô hình có thể đoán bệnh qua việc trường bị thiếu | Kiểm tra ở bước EDA, chọn các trường dùng được và ghi thành ADR |
| Khoảng 42% ca ở PAD-UFES-20 không sinh thiết, nhãn có thể sai | Xem xét khi phân tích các ca mọi mô hình đều sai |
| Derm Foundation có thể đã thấy ảnh HAM10000 hoặc PAD-UFES-20 khi huấn luyện (model card chỉ ghi "additional public images") | Không dùng để kết luận H3; trình bày như mốc tham chiếu và nêu rõ rủi ro trong mục Hạn chế |
| Một backbone lỗi quyền truy cập hoặc phiên bản thư viện | Không dành quá 1 giờ cho một model; bỏ qua và chạy với các backbone còn lại |
| Không kịp tiến độ | Mốc kiểm tra khi pipeline chạy hết từ đầu đến cuối; nếu trễ thì cắt Mondrian CP và phần minh họa vùng ảnh |

Để kịp hạn nộp, đề tài không fine-tune toàn bộ CNN, không thử các kỹ thuật thích ứng miền lúc chạy và không thêm bộ dữ liệu thứ ba. Demo triển khai (API và giao diện thử) chỉ làm khi báo cáo đã xong.

| Việc chính | Ước lượng |
| --- | --- |
| Tải dữ liệu, EDA, gộp nhãn, chia tập, trích đặc trưng ảnh | 2 ngày |
| Mốc kiểm tra: pipeline chạy hết từ đầu đến cuối | 1 ngày |
| Chọn cấu hình bộ phân loại, thí nghiệm E1 và E2 | 2 ngày |
| Thí nghiệm E3, phân tích lỗi | 2 ngày |
| Viết báo cáo, đọc chéo | 2 ngày |
| Demo triển khai, nếu còn thời gian | 0,5 ngày |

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
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD 2016*.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426.
