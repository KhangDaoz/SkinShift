# PAD-UFES-20

Miền đích của đề tài: ảnh lâm sàng chụp bằng điện thoại. Số liệu trong file này tính từ `data/PAD-UFES-20/metadata.csv` và các file ảnh.

## Nguồn

- Pacheco, A. G. C. et al. (2020). PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones. *Data in Brief*, 32, 106221.
- Bản gốc: Mendeley Data, doi:10.17632/zr7vgbcyr2. License CC BY 4.0.
- Dữ liệu thu thập tại chương trình PAD của Đại học Liên bang Espírito Santo (UFES), Brazil, bằng nhiều mẫu điện thoại khác nhau.

## Kích thước

| | Số lượng |
| --- | --- |
| Ảnh | 2.298 |
| Bệnh nhân (`patient_id`) | 1.373 |
| Giá trị `lesion_id` khác nhau | 1.641 |

- Ảnh PNG, nằm trong `imgs_part_{1,2,3}/imgs_part_{1,2,3}/`.
- Kích thước ảnh rất khác nhau: 1.450 kích thước khác nhau, chiều rộng từ 147 tới 3.474 điểm ảnh, trung vị khoảng 780. Phần lớn ảnh đã được cắt vuông.
- 1.440 ảnh ở chế độ RGBA, 858 ảnh ở chế độ RGB. Khi đọc ảnh phải chuyển về RGB.
- Một bệnh nhân có 1–10 ảnh. 829 bệnh nhân có 1 ảnh, 328 có 2 ảnh và 216 có từ 3 ảnh trở lên.
- 250 giá trị `lesion_id` xuất hiện ở nhiều bệnh nhân, nên `lesion_id` không dùng được làm nhóm. Nhóm khi chia tập và bootstrap là `patient_id` ([ADR 0001](../decisions/0001-chia-tap.md)).
- 160 bệnh nhân có tổn thương thuộc nhiều lớp chung khác nhau.

## Nhãn

| `diagnostic` | Lớp chung | Ảnh | Bệnh nhân | Đã sinh thiết |
| --- | --- | --- | --- | --- |
| BCC | BCC | 845 | 513 | 845 |
| ACK | AK/SCC | 730 | 525 | 178 |
| NEV | NEV | 244 | 185 | 60 |
| SEK | BKL/SEK | 235 | 176 | 15 |
| SCC | AK/SCC | 192 | 133 | 192 |
| MEL | MEL | 52 | 36 | 52 |

Sau khi gộp: AK/SCC 922 ảnh (631 bệnh nhân), BCC 845, NEV 244, BKL/SEK 235, MEL 52.

Độ tin cậy của nhãn:

- 1.342 ảnh (58,4%) được xác nhận bằng sinh thiết. Mọi ảnh BCC, SCC và MEL đều đã sinh thiết.
- Phần lớn ACK, NEV và SEK được chẩn đoán lâm sàng bởi bác sĩ da liễu, không có sinh thiết. Các nhãn này có thể sai. Phân tích lỗi cần xét điều này với các ca mọi mô hình đều sai.
- Vì `biopsed` luôn đúng với BCC, SCC và MEL, trường này lộ nhãn và không được dùng ([ADR 0003](../decisions/0003-truong-lam-sang.md)).

## Trường

| Nhóm | Trường | Thiếu | Dùng |
| --- | --- | --- | --- |
| Mã | `patient_id`, `lesion_id`, `img_id` | Không | `patient_id` làm nhóm |
| Nhân khẩu | `age` (6–94) | Không | Có, tập `common` |
| Vị trí | `region`, 14 giá trị | Không | Có, gom 5 nhóm, tập `common` |
| Triệu chứng | `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation` | Dạng `UNK` | Có, tập `pad` |
| Thiếu theo lớp | `smoke`, `drink`, `background_father`, `background_mother`, `pesticide`, `gender`, `skin_cancer_history`, `cancer_history`, `has_piped_water`, `has_sewage_system`, `fitspatrick`, `diameter_1`, `diameter_2` | 61% ở ACK, 69% ở NEV, 80–83% ở SEK, 0% ở BCC, SCC và MEL | Không. `fitspatrick` chỉ dùng mô tả nhóm con |
| Lộ nhãn | `biopsed` | Không | Không |

Tỷ lệ `UNK` của triệu chứng theo lớp gốc:

| Trường | ACK | BCC | MEL | NEV | SCC | SEK |
| --- | --- | --- | --- | --- | --- | --- |
| `grew` | 0,8% | 31,5% | 21,2% | 14,8% | 39,1% | 3,4% |
| `changed` | 0,3% | 31,5% | 17,3% | 14,8% | 39,1% | 3,4% |
| Bốn trường còn lại | ≤ 2,1% ở mọi lớp | | | | | |

`UNK` của `grew` và `changed` vẫn mang thông tin về nhãn sau khi điền giá trị phổ biến nhất. Đây là một hạn chế đã nêu trong [ADR 0003](../decisions/0003-truong-lam-sang.md).

`fitspatrick` có 804 ảnh thiếu (35%). Ở các ảnh có giá trị, phần lớn là type 2 (876) và type 3 (392). Type 4–6 chỉ có 73 ảnh, nên nhóm con theo tông da tối chỉ dùng để mô tả.

## Vị trí

| Nhóm | Giá trị `region` | Ảnh |
| --- | --- | --- |
| Đầu cổ | `FACE`, `NOSE`, `NECK`, `EAR`, `LIP`, `SCALP` | 935 |
| Thân | `CHEST`, `BACK`, `ABDOMEN` | 564 |
| Chi trên | `FOREARM`, `ARM`, `HAND` | 710 |
| Chi dưới | `THIGH`, `FOOT` | 89 |
| Khác | không có | 0 |

## Nhận xét cho pipeline

- MEL chỉ có 52 ảnh từ 36 bệnh nhân. Chia 60/20/20 cho mỗi phần calib và test khoảng 7 bệnh nhân MEL ([ADR 0001](../decisions/0001-chia-tap.md)). Recall MEL chỉ dùng để mô tả.
- Tỷ lệ lớp khác hẳn HAM10000: AK/SCC và BCC chiếm 77% PAD-UFES-20, còn NEV chỉ 10,6%. Đây là lý do E1 có biến thể prior shift adjustment ([ADR 0005](../decisions/0005-conformal-prediction.md)).
- Độ phân giải chênh nhau hơn 20 lần. Đo độ nét phải resize về cùng chiều rộng 512 ([ADR 0006](../decisions/0006-do-net-anh.md)). Ảnh rộng dưới 512 điểm ảnh sẽ bị phóng to, nên độ nét đo được của chúng có xu hướng thấp hơn.
