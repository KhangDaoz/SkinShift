# Lời trình bày Nhóm 3 · 17 slide · khoảng 5–7 phút

[Bản trình chiếu](SkinShift-deck.pdf). Dòng *Nhìn* chỉ vị trí để lấy ý khi tập nói. Đoạn bên dưới là lời trình bày. Nếu quên câu, nhìn lại chi tiết in đậm rồi nói ý đó bằng lời của mình.

## Slide 1 · Giới thiệu

*Nhìn: tên đề tài dưới chữ SkinShift.*

Em là Đào Văn Khang. Hôm nay em xin đại diện Nhóm 3 trình bày đề tài **“Phân loại tổn thương da khi đổi từ ảnh soi da sang ảnh điện thoại”**.

## Slide 2 · Mục lục

*Nhìn: bốn mục từ Bài toán đến Kết luận.*

Bài trình bày của nhóm em gồm bốn phần: bài toán, phương pháp, kết quả và kết luận.

## Slide 3 · Đặt vấn đề

*Nhìn: ảnh soi da bên trái → ảnh điện thoại bên phải → dòng bài toán dưới hình.*

Phần đầu tiên là phần bài toán và dữ liệu. Hiện nay các mô trình trí tuệ nhân tạo được ứng dụng rất nhiều trong lĩnh vực y tế sử dụng để dự đoán bệnh, một trong đó là phân loại tổn thương da. Đầu vào của mô hình là một bức ảnh đầu ra sẽ là một nhãn dự đoán xem đó là tổn thương da nào. Trên slide là hai ảnh cùng thuộc lớp AK/SCC. Bên trái là ảnh soi da, có ánh sáng và độ phóng đại được kiểm soát. Bên phải là ảnh điện thoại, độ nét thay đổi và có nhiều vùng da xung quanh hơn.

## Slide 4 · Nghiên cứu liên quan

*Nhìn: mốc 2020 → 2022 → 2023 → dòng “Khoảng trống”.*

Các nghiên cứu trước đây cho thấy thông tin lâm sàng giúp phân loại ảnh điện thoại, mô hình giảm độ chính xác trên ảnh lâm sàng đa dạng, khi phân bố dữ liệu thay đổi, độ bao phủ của conformal có thể thấp hơn mục tiêu.

## Slide 5 · Bốn giả thuyết

*Nhìn: đọc theo bốn hàng H1 → H2 → H3 → H4.*

Do đó, nhóm em đặt ra câu hỏi **trên cùng ảnh điện thoại, mô hình nguồn kém mô hình đích bao nhiêu phần trăm?** Nhóm kiểm tra bốn giả thuyết sau.

**H1** — Trên cùng tập ảnh điện thoại, mô hình nguồn có độ chính xác cân bằng thấp hơn mô hình đích

**H2** — Thông tin lâm sàng giúp mô hình phân loại tốt hơn, nhất là khi ảnh kém chất lượng

**H3** — Độ bền vững của đặc trưng ảnh khi chuyển từ ảnh soi da sang ảnh điện thoại phụ thuộc vào kiến trúc mạng và phương thức tiền huấn luyện của backbone

**H4** — Tập dự đoán hiệu chuẩn trên ảnh soi da có độ bao phủ dưới 90% trên ảnh điện thoại

## Slide 6 · Cơ sở lý thuyết

*Nhìn: hai đường cong bên trái → CNN, ViT và PCA bên phải.*

Tiếp theo là phần phương pháp, trước tiên nhóm em trình bày các cơ sở lý thuyết để xây dựng phương pháp nhằm kiểm tra bốn giả thuyết. Chúng ta có thể hiểu đơn giản đổi miền là mô hình được huẩn luyện trên một tập dữ liệu nguồn, nhưng khi áp dụng vào tập dữ liệu đích, phân bố dữ liệu đã thay đổi. Khi đó, mô hình sẽ gặp khó khăn trong việc phân loại chính xác. Các backbone CNN và ViT được huấn luyện sẵn trên có thể biến ảnh thành dãy số đặc trưng. Nhóm em dùng PCA để giảm số chiều của dãy số đặc trưng này.

## Slide 7 · Bộ phân loại và cách chấm

*Nhìn: năm bộ phân loại bên trái → BA ở giữa → danh sách nhãn bên phải.*

Bên trái là năm bộ phân loại nhóm thử, gồm hồi quy logistic, KNN, SVM, XGBoost và TabPFN. Ở giữa là **balanced accuracy**, tức lấy trung bình tỷ lệ nhận đúng của từng lớp. Còn bên phải, mô hình có thể gợi ý nhiều nhãn cho một ảnh. Ví dụ trên hình, danh sách có BCC và AK/SCC. Vì bệnh thật là AK/SCC nên ảnh này được tính là bao phủ đúng.

## Slide 8 · Bộ ảnh soi da HAM10000 và bộ ảnh điện thoại PAD-UFES-20

*Nhìn: tên và số ảnh của hai bộ → hàng AK/SCC.*

Hai bộ dữ liệu chính mà nhóm em sử dụng là **HAM10000** và **PAD-UFES-20**. HAM có 9.758 ảnh soi da sau khi lọc về năm lớp chung, còn PAD có 2.298 ảnh điện thoại.

## Slide 9 · Quy trình và cách chia tập

*Nhìn: ảnh → backbone → PCA và thông tin lâm sàng → bộ phân loại.*

Theo sơ đồ, ảnh đi qua backbone để lấy đặc trưng, qua PCA để giảm chiều, rồi ghép với tuổi và vị trí tổn thương trước khi đưa vào bộ phân loại. Để tránh rò rỉ dữ liệu, **HAM chia theo tổn thương, PAD chia theo bệnh nhân**. Như vậy ảnh của cùng một bệnh nhân PAD luôn nằm chung một tập.

## Slide 10 · Thiết lập thí nghiệm

*Nhìn: số 458 → ba ô E1, E2, E3 → ô khoảng tin cậy.*

Cả ba thí nghiệm cùng chấm trên **458 ảnh điện thoại của 275 bệnh nhân**. E1 so hai miền huấn luyện. E2 so ba đầu vào: chỉ ảnh, chỉ lâm sàng và cả hai. Ở E3, **459 ảnh PAD dùng để chọn ngưỡng**, còn **458 ảnh khác dùng để chấm**. Để tính khoảng tin cậy, nhóm lấy mẫu lại theo bệnh nhân 2.000 lần, dùng cùng mẫu cho các mô hình được so sánh.

## Slide 11 · E1 — Mức giảm khi đổi miền

*Nhìn: hàng SigLIP 2, hai giá trị 46,6% và 78,0% → tiêu đề.*

Sau khi chạy các thực nghiệm kết quả mà nhóm em thu được về giả thuyết thứ nhất trên ảnh điện thoại mô hình nguồn đều kém mô hình đích giảm từ **24% đến 53%**.

## Slide 12 · E1 — So sánh backbone

*Nhìn: đường dọc tại 0 → số 6/6 bên phải.*

Giả thuyết H3 về độ bền vững của đặc trưng ảnh khi chuyển từ ảnh soi da sang ảnh điện thoại phụ thuộc vào kiến trúc mạng và phương thức tiền huấn luyện của backbone. Nhóm em so sánh năm backbone, trong đó SigLIP 2 đạt BA cao nhất trên PAD. Nhóm chưa thấy bằng chứng để xếp hạng các backbone khác do các khoảng tin cậy đều chứa không các mô hình không ổn định mô hình nào tốt hơn mô hình nào.

## Slide 13 · E2 — Thông tin lâm sàng

*Nhìn: cột “Ảnh” và “Cả hai” trong từng cụm → ô ảnh mờ bên phải.*

Giả thuyết chứng minh thông tin lâm sàng giúp mô hình phân loại tốt hơn khi sử dụng thêm thông tin lâm sàng có thể cải thiện từ 4,4% đến 8,0% độ chính xác cân bằng.

## Slide 14 · E3 — Đọc độ bao phủ cùng số nhãn

*Nhìn: hai hàng đầu → hàng thứ ba, đọc ngang từ 90,6% sang 3,13.*

Trên ảnh soi da, độ bao phủ là **91%**. Sang ảnh điện thoại chỉ còn **59,2%**. Ở hàng cuối, nhóm dùng 459 ảnh PAD để chọn ngưỡng riêng cho từng bệnh thì độ bao phủ có thể cải thiện **90,6%**

## Slide 15 · Phân tích lỗi

*Nhìn: ô số 9 ở hàng AK/SCC → hai số 24 và 17 bên phải.*

Mô hình hiện tại chỉ nhận đúng **9 trong 184 ảnh AK/SCC**. Xét riêng 44 ảnh SCC, có **24 ảnh bị đoán thành BCC**: sai tên bệnh nhưng vẫn xếp vào nhóm dương tính. **17 ảnh bị đoán thành BKL/SEK**, giả thuyết mà nhóm đưa ra là do một số ảnh SCC chụp bằng điện thoại trong tập kiểm thử cso thể có đặc điểm giống BCC trong bộ soi da khi dùng đẻ huẩn luyện do đó mô hình dự đoan sai.

## Slide 16 · Kết luận

*Nhìn: bốn hàng H1–H4 → dòng “Hướng phát triển”.*

Với H1, mô hình nguồn có BA thấp hơn mô hình đích khoảng **24% đến 53%**. Với H2, thêm thông tin lâm sàng giúp phân loại tốt hơn. Chênh lệch BA là **4,4% khi đổi miền** và **8,0% khi cùng miền**. Nhóm chưa thấy ảnh mờ được lợi nhiều hơn. Với H3, nhóm chưa đủ bằng chứng xếp hạng backbone. Với H4, khi giữ ngưỡng HAM, độ bao phủ của LAC giảm từ **91% xuống 59,2%** trên ảnh điện thoại. 

## Slide 17 · Cảm ơn

*Nhìn: dòng cảm ơn.*

Phần trình bày của Nhóm 3 đến đây là hết. Em cảm ơn thầy và các bạn đã lắng nghe. Em xin phép nhận câu hỏi ạ.