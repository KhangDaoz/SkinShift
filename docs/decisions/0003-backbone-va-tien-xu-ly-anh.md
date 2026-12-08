# 0003. Danh sách backbone và tiền xử lý ảnh

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-08
- **Người quyết định:** chờ thành viên nhóm duyệt (AI agent soạn trong bản thử)
- **Liên quan:** `src/skinshift/features/backbones.py`, `configs/extract_features.json`

## Bối cảnh

Proposal liệt kê năm backbone: EfficientNet-B3, DINOv3 ConvNeXt, DINOv3 ViT-B/16, SigLIP 2 và Derm Foundation. Bản thử ban đầu chạy trên máy không có GPU; máy lên 96°C khi trích đặc trưng nên mọi lần chạy cho báo cáo được chuyển sang Kaggle (một GPU T4). Đo trên CPU của máy cá nhân: EfficientNet-B3 khoảng 10 ảnh/s, DINOv3 ConvNeXt-Tiny 18 ảnh/s, DINOv3 ViT-B/16 9 ảnh/s, SigLIP 2 base 9,5 ảnh/s. Ảnh PAD-UFES-20 là ảnh vuông đã cắt quanh tổn thương, cạnh 224–2.700 điểm ảnh. Ảnh HAM10000 là 600×450.

## Các lựa chọn

### Lựa chọn 1: đủ năm backbone

- Ưu điểm: đúng proposal.
- Nhược điểm: Derm Foundation là SavedModel TensorFlow (ResNet101x3, ảnh vào 448×448), phải thêm TensorFlow vào pipeline vốn chỉ dùng PyTorch. Model card không loại trừ việc đã thấy HAM10000 hoặc PAD-UFES-20, nên kết quả của nó không dùng được để kết luận H3.

### Lựa chọn 2: bốn backbone, bỏ Derm Foundation

- Ưu điểm: một framework duy nhất; không có rủi ro rò rỉ từ dữ liệu huấn luyện của model.
- Nhược điểm: mất mốc tham chiếu chuyên ngành da liễu.

## Quyết định

Chọn lựa chọn 2. Derm Foundation trong proposal chỉ là mốc tham chiếu và không dùng để kết luận H3, nên bỏ nó không ảnh hưởng tới giả thuyết nào.

| Tên | Model | Kích thước vào | Chiều | Kiểu học |
| --- | --- | --- | --- | --- |
| `efficientnet_b3` | `timm/efficientnet_b3.ra2_in1k` | 288 | 1.536 | CNN, có nhãn ImageNet-1k |
| `dinov3_convnext_tiny` | `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` | 224 | 768 | CNN, tự giám sát LVD-1689M |
| `dinov3_vitb16` | `facebook/dinov3-vitb16-pretrain-lvd1689m` | 224 | 768 | ViT, tự giám sát LVD-1689M |
| `siglip2_base` | `google/siglip2-base-patch16-224` | 224 | 768 | ViT, đối sánh ảnh và chữ |

Chọn ConvNeXt-Tiny, bản nhỏ nhất của DINOv3 ConvNeXt, để đặc trưng có cùng 768 chiều như hai ViT. Tiền xử lý giống nhau cho mọi ảnh: resize cạnh ngắn về kích thước vào bằng bicubic, cắt vuông ở giữa, chuẩn hóa theo thống kê của từng backbone. Vector đặc trưng là `pooler_output` (DINOv3, SigLIP 2) hoặc global average pooling (EfficientNet-B3).

## Hệ quả

- H3 so sánh bốn backbone khác nhau cùng lúc về kiến trúc, kích thước và dữ liệu huấn luyện. Kết luận về nguyên nhân phải nêu giới hạn này.
- Cắt vuông ở giữa làm mất khoảng 12% mỗi cạnh dài của ảnh HAM10000. Tổn thương nằm ở giữa ảnh nên ảnh hưởng nhỏ.
- Nếu cần mốc tham chiếu chuyên ngành, có thể thêm Derm Foundation bằng một ADR mới và một bước trích đặc trưng riêng bằng TensorFlow.
