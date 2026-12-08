# PAD-UFES-20

## Nguồn

- Bài báo: Pacheco và cộng sự (2020), *PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones*, *Data in Brief* 32, 106221.
- Bản gốc: Mendeley Data, doi:10.17632/zr7vgbcyr2.1, giấy phép CC BY 4.0.
- Bản nhóm dùng: Kaggle `mahdavi1202/skin-cancer`.
- Vai trò trong đề tài: miền đích. Ảnh lâm sàng chụp bằng điện thoại trong chương trình PAD (*Dermatological Assistance Program*) của Đại học Liên bang Espírito Santo, Brazil.

## Cấu trúc thư mục

Nhóm giữ nguyên cấu trúc của bản Kaggle:

```text
data/PAD-UFES-20/
  metadata.csv
  imgs_part_1/imgs_part_1/PAT_*.png   911 ảnh
  imgs_part_2/imgs_part_2/PAT_*.png   659 ảnh
  imgs_part_3/imgs_part_3/PAT_*.png   728 ảnh
```

Tên file có dạng `PAT_<bệnh nhân>_<tổn thương>_<ảnh>.png`. Hai phần đầu của tên file khớp với `patient_id` và `lesion_id` trong metadata.

## Quy mô

- Bộ dữ liệu có 2.298 ảnh của 1.373 bệnh nhân. Trung bình mỗi bệnh nhân có 1,67 ảnh, nhiều nhất 10 ảnh.
- `lesion_id` không duy nhất giữa các bệnh nhân: 250 giá trị `lesion_id` xuất hiện ở hai bệnh nhân trở lên, với chẩn đoán khác nhau. Một tổn thương thực sự được xác định bằng cặp (`patient_id`, `lesion_id`). Theo cặp này, bộ dữ liệu có 1.891 tổn thương. Bài báo ghi 1.641 tổn thương, bằng số giá trị `lesion_id` khác nhau.
- 1.018 bệnh nhân có một tổn thương. 355 bệnh nhân có từ 2 đến 8 tổn thương, và 179 bệnh nhân có tổn thương thuộc từ hai bệnh trở lên.
- Đơn vị nhóm khi chia tập và khi bootstrap là `patient_id`. Cách này chặt hơn nhóm theo tổn thương và tránh được lỗi của `lesion_id`.

## Trường dữ liệu

| Nhóm | Trường | Ghi chú |
| --- | --- | --- |
| Định danh | `patient_id`, `lesion_id`, `img_id` | Xem mục Quy mô về `lesion_id` |
| Nhãn | `diagnostic` | 6 mã, xem mục Nhãn |
| Cách xác nhận | `biopsed` | Lộ nhãn, không dùng làm đặc trưng |
| Luôn có | `age` (6–94 tuổi), `region` (14 vị trí) | |
| Triệu chứng do bệnh nhân kể | `itch` (ngứa), `grew` (to ra), `hurt` (đau), `changed` (thay đổi), `bleed` (chảy máu), `elevation` (gồ lên) | Chuỗi `TRUE`, `FALSE`, `UNK` |
| Thiếu theo lớp | `smoke`, `drink`, `background_father`, `background_mother`, `pesticide`, `gender`, `skin_cancer_history`, `cancer_history`, `has_piped_water`, `has_sewage_system`, `fitspatrick` (tông da Fitzpatrick, tên cột sai chính tả từ bản gốc), `diameter_1`, `diameter_2` | Thiếu ở khoảng 35% ảnh |

## Nhãn

| `diagnostic` | Bệnh | Số ảnh | Số tổn thương | Số bệnh nhân | Tỷ lệ sinh thiết | Lớp chung |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| BCC | Ung thư tế bào đáy | 845 | 652 | 513 | 100% | BCC |
| ACK | Dày sừng quang hóa | 730 | 644 | 525 | 24% | AK/SCC |
| NEV | Nốt ruồi | 244 | 216 | 185 | 25% | NEV |
| SEK | Dày sừng tiết bã | 235 | 198 | 176 | 6% | BKL/SEK |
| SCC | Ung thư tế bào vảy, gồm cả bệnh Bowen | 192 | 145 | 133 | 100% | AK/SCC |
| MEL | Ung thư hắc tố | 52 | 36 | 36 | 100% | MEL |

Sau khi gộp, phân bố lớp như sau: AK/SCC 40,1%, BCC 36,8%, NEV 10,6%, BKL/SEK 10,2%, MEL 2,3%. HAM10000 có phân bố khác hẳn, với NEV chiếm 68,7%. Vì vậy hai miền khác nhau cả về tỷ lệ lớp (*label shift*), không chỉ về ảnh.

### Cách gộp ACK và SCC

| Thành phần | HAM10000 `akiec` | PAD-UFES-20 |
| --- | --- | --- |
| Dày sừng quang hóa | Có | ACK |
| Ung thư tế bào vảy tại chỗ (bệnh Bowen) | Có | Nằm trong SCC, theo nhóm tác giả |
| Ung thư tế bào vảy xâm lấn | Không | Nằm trong SCC |

- HAM10000 không có nhãn SCC riêng, nên không tách AK và SCC thành hai lớp chung được.
- Nếu chỉ ánh xạ ACK sang `akiec` và bỏ SCC, nhóm sẽ mất 192 ảnh ung thư. Phần bệnh Bowen vốn có trong `akiec` cũng mất theo. Vì vậy ACK và SCC được gộp thành AK/SCC.
- Phần lệch còn lại là SCC xâm lấn: mô hình học trên HAM10000 chưa từng thấy loại tổn thương này. Đây là *concept shift* trong cùng một lớp, tách biệt với suy giảm do chất lượng ảnh. Để đo phần lệch này, file chia tập giữ cột nhãn gốc. Phần phân tích lỗi báo cáo recall của lớp AK/SCC riêng trên ảnh ACK và riêng trên ảnh SCC.
- AK/SCC gộp cả tổn thương tiền ung thư lẫn ung thư, nên mô hình không phân biệt được hai mức này. Dự đoán AK/SCC chỉ nên hiểu là cần bác sĩ khám.
- SEK chỉ là một phần của `bkl` trong HAM10000. Miền đích là tập con của miền nguồn, nên phép gộp này ít rủi ro hơn.

## Độ tin cậy của nhãn

- 58,4% ảnh có sinh thiết. Mọi ảnh BCC, SCC và MEL đều được sinh thiết.
- Phần lớn ảnh ACK, NEV và SEK được bác sĩ da liễu chẩn đoán lâm sàng, không có sinh thiết. Nhãn của ba lớp này vì vậy có thể sai.
- Khi phân tích lỗi, các ca thuộc ba lớp này mà mọi mô hình đều đoán sai cần được xem xét khả năng nhãn sai.

## Rủi ro rò rỉ nhãn qua metadata

1. `biopsed` gần như cho biết nhãn, vì BCC, SCC và MEL luôn được sinh thiết. Nhóm không dùng trường này làm đặc trưng.
2. 13 trường trong nhóm "Thiếu theo lớp" chỉ thiếu ở ACK (61–62%), NEV (69–70%) và SEK (80–83%). Ở BCC, SCC và MEL, các trường này không thiếu ảnh nào. Vì vậy việc một trường bị thiếu gần như cho biết tổn thương lành tính hay tiền ung thư. Nếu dùng các trường này, mô hình có thể học quy luật thiếu dữ liệu thay vì học từ ảnh.
3. Giá trị `UNK` của `grew` và `changed` chiếm 31–39% ở BCC và SCC, 15–21% ở NEV và MEL, và dưới 3% ở ACK và SEK. Một cột cờ "bị thiếu" cho hai trường này cũng sẽ lộ một phần nhãn.

Việc chọn trường lâm sàng nào được dùng sẽ quyết định sau EDA và ghi thành ADR.

## Nhận xét EDA

Phần này được bổ sung sau bước EDA.
