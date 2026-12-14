# 0002. Danh sách backbone và tiền xử lý ảnh

- **Trạng thái:** Đề xuất. Phần về Derm Foundation bị thay thế bởi [0007](0007-bo-derm-foundation.md)
- **Ngày:** 2026-12-13
- **Người quyết định:** KhangDaoz
- **Liên quan:** [plan chạy toàn bộ pipeline](../plans/2026-12-13-chay-toan-bo-pipeline.md), [ADR 0007](0007-bo-derm-foundation.md)

## Bối cảnh

Proposal liệt kê năm backbone giữ nguyên trọng số: EfficientNet-B3, DINOv3 ConvNeXt, DINOv3 ViT-B/16, SigLIP 2 và Derm Foundation. Derm Foundation là SavedModel TensorFlow, ảnh vào 448×448, vector 6144 chiều. Model card không loại trừ việc model đã thấy HAM10000 hoặc PAD-UFES-20. Các backbone còn lại chạy bằng PyTorch. Proposal chưa chốt kích thước của DINOv3 ConvNeXt và SigLIP 2.

## Các lựa chọn

### Lựa chọn 1: bốn backbone PyTorch, bỏ Derm Foundation

- Ưu điểm: một framework, không có rủi ro rò rỉ từ dữ liệu huấn luyện của model.
- Nhược điểm: mất mốc tham chiếu chuyên ngành da liễu mà proposal đã nêu.

### Lựa chọn 2: đủ năm backbone, Derm Foundation chỉ làm mốc tham chiếu

- Ưu điểm: đúng proposal, có mốc so sánh với một model chuyên ảnh da.
- Nhược điểm: cần thêm TensorFlow vào môi trường và tải trọng số gated từ Hugging Face.

## Quyết định

Chọn lựa chọn 2. Derm Foundation không được chọn làm backbone chính và không dùng để kết luận H3. [ADR 0007](0007-bo-derm-foundation.md) bỏ Derm Foundation khỏi lần chạy báo cáo. Dòng của nó trong bảng dưới được giữ để lưu lại quyết định ban đầu.

| Tên | Model | Ảnh vào | Chiều | Kiểu học |
| --- | --- | --- | --- | --- |
| `efficientnet_b3` | `timm/efficientnet_b3.ra2_in1k` | 288 | 1.536 | CNN, có nhãn ImageNet-1k |
| `dinov3_convnext_tiny` | `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` | 224 | 768 | CNN, tự giám sát |
| `dinov3_vitb16` | `facebook/dinov3-vitb16-pretrain-lvd1689m` | 224 | 768 | ViT, tự giám sát |
| `siglip2_base` | `google/siglip2-base-patch16-224` | 224 | 768 | ViT, đối sánh ảnh và chữ |
| `derm_foundation` | `google/derm-foundation` | 448 | 6.144 | BiT-M ResNet101x3, ảnh da liễu |

- DINOv3 ConvNeXt dùng bản Tiny để có cùng 768 chiều với hai ViT.
- Tiền xử lý: resize cạnh ngắn về kích thước ảnh vào bằng bicubic, cắt vuông ở giữa, chuẩn hóa theo thống kê của từng backbone.
- Vector đặc trưng là `pooler_output` (DINOv3, SigLIP 2), global average pooling (EfficientNet-B3), hoặc embedding đầu ra của Derm Foundation.
- Backbone chính cho E2 và E3 là backbone có balanced accuracy cao nhất trên validation HAM10000, chọn trong bốn backbone PyTorch.

## Hệ quả

- H3 so sánh bốn backbone khác nhau cùng lúc về kiến trúc, kích thước và dữ liệu tiền huấn luyện. Kết luận về nguyên nhân phải nêu giới hạn này.
- Kết quả Derm Foundation được trình bày riêng, kèm ghi chú rủi ro rò rỉ trong mục Hạn chế.
- Cắt vuông ở giữa làm mất một phần cạnh dài của ảnh HAM10000 600×450. Tổn thương thường nằm giữa ảnh nên ảnh hưởng nhỏ.

## Tham khảo

- Tan, M., & Le, Q. (2019). EfficientNet. *ICML 2019*.
- Siméoni, O. et al. (2025). DINOv3. Meta AI.
- Tschannen, M. et al. (2025). SigLIP 2. Google DeepMind.
- Derm Foundation model card: https://huggingface.co/google/derm-foundation
