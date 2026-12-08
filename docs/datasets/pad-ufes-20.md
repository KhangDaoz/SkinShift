# PAD-UFES-20

## Nguồn

- Bài báo: Pacheco và cộng sự (2020), *Data in Brief* 32, 106221.
- Bản gốc: Mendeley Data, doi:10.17632/zr7vgbcyr2.1, giấy phép CC BY 4.0.
- Vai trò trong đề tài: miền đích, ảnh lâm sàng chụp bằng điện thoại tại chương trình PAD của Đại học Liên bang Espírito Santo (Brazil).

## Cấu trúc thư mục

```text
data/PAD-UFES-20/
  metadata.csv
  imgs_part_1/imgs_part_1/PAT_*.png
  imgs_part_2/imgs_part_2/PAT_*.png
  imgs_part_3/imgs_part_3/PAT_*.png
```

Ảnh PNG đã được cắt vuông quanh tổn thương, cạnh từ 224 đến khoảng 2.700 điểm ảnh (trung vị khoảng 760). Ảnh đến từ nhiều điện thoại nên khác nhau về độ nét, ánh sáng và nền.

## Quy mô

- 2.298 ảnh, 1.641 tổn thương, 1.373 bệnh nhân. Mỗi bệnh nhân trung bình 1,67 ảnh, tối đa 10.
- Đơn vị nhóm khi chia tập và bootstrap là `patient_id`, chặt hơn `lesion_id`.

## Trường dữ liệu

| Nhóm | Trường | Ghi chú |
| --- | --- | --- |
| Định danh | `patient_id`, `lesion_id`, `img_id` | |
| Nhãn | `diagnostic`, `biopsed` | `biopsed` lộ nhãn: BCC, SCC, MEL luôn được sinh thiết |
| Luôn có | `age`, `region` (14 vị trí) | |
| Triệu chứng | `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation` | `TRUE`, `FALSE`, `UNK` |
| Thiếu theo lớp | `smoke`, `drink`, `background_father`, `background_mother`, `pesticide`, `gender`, `skin_cancer_history`, `cancer_history`, `has_piped_water`, `has_sewage_system`, `fitspatrick`, `diameter_1`, `diameter_2` | Thiếu 61% ở ACK, 69% ở NEV, 80% ở SEK và 0% ở BCC, SCC, MEL |

## Nhãn

| `diagnostic` | Bệnh | Số ảnh | Số bệnh nhân | Tỷ lệ sinh thiết | Lớp chung |
| --- | --- | ---: | ---: | ---: | --- |
| BCC | Ung thư tế bào đáy | 845 | 513 | 100% | BCC |
| ACK | Dày sừng quang hóa | 730 | 525 | 24% | AK/SCC |
| NEV | Nốt ruồi | 244 | 185 | 25% | NEV |
| SEK | Dày sừng tiết bã | 235 | 176 | 6% | BKL/SEK |
| SCC | Ung thư tế bào vảy | 192 | 133 | 100% | AK/SCC |
| MEL | Ung thư hắc tố | 52 | 36 | 100% | MEL |

## Độ tin cậy của nhãn

58,4% ảnh có sinh thiết. Ảnh không sinh thiết thuộc ACK, NEV và SEK, được chẩn đoán lâm sàng bởi bác sĩ da liễu. Nhãn của ba lớp này vì vậy có thể sai.

## Nhận xét EDA

Chi tiết và biểu đồ trong `notebooks/eda_pad_ufes_20.ipynb`.

- Phân bố lớp khác hẳn HAM10000: AK/SCC 40,1%, BCC 36,8%, NEV 10,6%, BKL/SEK 10,2%, MEL 2,3%.
- 13 trường chỉ thiếu ở ACK, NEV và SEK. Việc một trường bị thiếu gần như cho biết ca đó không phải BCC, SCC hay MEL. Các trường này không được dùng (ADR 0002).
- `UNK` của `grew` và `changed` chiếm 31–39% ở BCC và SCC nhưng dưới 1% ở ACK, nên không dùng cờ thiếu cho nhóm triệu chứng.
- Vị trí tập trung ở đầu cổ (40,7%) và chi trên (30,9%), vùng hay phơi nắng. HAM10000 tập trung ở thân.
- Độ nét (phương sai Laplacian) khác nhau giữa các lớp: trung vị NEV 18,7 và MEL 24,6, so với AK/SCC 46,2. Phân tích ảnh nét và ảnh mờ phải tính đến việc hai nhóm có tỷ lệ lớp khác nhau.
