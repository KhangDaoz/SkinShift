# PAD-UFES-20

Miền đích của đề tài: ảnh tổn thương da chụp bằng điện thoại, kèm thông tin lâm sàng.

## Nguồn và giấy phép

- Bài báo: Pacheco, A. G. C. et al. (2020). PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones. *Data in Brief*, 32, 106221.
- Bản gốc: Mendeley Data, doi:10.17632/zr7vgbcyr2.1, giấy phép CC BY 4.0.
- Bản dùng trên Kaggle: [`mahdavi1202/skin-cancer`](https://www.kaggle.com/datasets/mahdavi1202/skin-cancer), CC BY 4.0. Trong kernel, bộ này được gắn ở `/kaggle/input/datasets/mahdavi1202/skin-cancer/`, với ảnh lồng hai cấp (`imgs_part_1/imgs_part_1/*.png`).
- Ở máy cá nhân, dữ liệu đặt trong `data/PAD-UFES-20/`.

## Kích thước và cấu trúc

| Mục | Giá trị |
| --- | --- |
| Ảnh | 2.298 ảnh PNG, độ phân giải khác nhau giữa các điện thoại |
| Bệnh nhân (`patient_id`) | 1.373 |
| Metadata | `metadata.csv`, 26 cột |

## Ý nghĩa các trường

| Nhóm | Trường |
| --- | --- |
| Định danh | `patient_id`, `lesion_id` (250 `lesion_id` trùng giữa nhiều bệnh nhân, nên không dùng làm nhóm), `img_id` |
| Nhãn | `diagnostic`: `ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`; `biopsed`: nhãn có được xác nhận bằng sinh thiết không |
| Bệnh nhân | `age`, `gender`, `smoke`, `drink`, `background_father`, `background_mother`, `pesticide`, `skin_cancer_history`, `cancer_history`, `has_piped_water`, `has_sewage_system`, `fitspatrick` |
| Tổn thương | `region`, `diameter_1`, `diameter_2`, và sáu triệu chứng `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation` (giá trị `TRUE`, `FALSE`, `UNK`) |

## Nhãn dùng trong đề tài

| Lớp chung | `diagnostic` | Ảnh |
| --- | --- | --- |
| AK/SCC | `ACK`, `SCC` | 730 + 192 |
| BCC | `BCC` | 845 |
| BKL/SEK | `SEK` | 235 |
| MEL | `MEL` | 52 (36 bệnh nhân) |
| NEV | `NEV` | 244 |

## Độ tin cậy của nhãn

41,6% ảnh không được sinh thiết. Tỷ lệ sinh thiết là 100% ở BCC, SCC và MEL, nhưng chỉ 24% ở ACK, 25% ở NEV và 6% ở SEK. Nhãn của các lớp lành tính phần lớn dựa trên chẩn đoán lâm sàng nên có thể sai. Phân tích lỗi xem tỷ lệ sinh thiết của các ca mà mọi mô hình đều sai.

## Nhận xét EDA

Notebook: [`notebooks/eda_pad_ufes20.ipynb`](../../notebooks/eda_pad_ufes20.ipynb). Hình: `reports/figures/eda_pad_ufes20.png`.

- 13 trường (gồm `gender`, `fitspatrick` và hai đường kính) thiếu ở 61–80% ảnh ACK, NEV và SEK, nhưng không thiếu ảnh nào ở BCC, SCC và MEL. Việc thiếu dữ liệu lộ nhãn, nên các trường này bị loại ([ADR 0003](../decisions/0003-truong-lam-sang.md)).
- Giá trị `UNK` của `grew` và `changed` chiếm 31,5% ở BCC và 39,1% ở SCC, nhưng chỉ 0,3–3,4% ở ACK và SEK.
- Phân bố lớp khác hẳn HAM10000: AK/SCC và BCC chiếm 77%, NEV chỉ 11%.
- Phương sai Laplacian trên ảnh xám rộng 512 điểm ảnh có trung vị 54,8, dao động từ 2,1 đến 3.175. Ngưỡng ảnh mờ lấy từ train ([ADR 0006](../decisions/0006-do-net-anh.md)).
