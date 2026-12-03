# SafeScreen AI

## 1. Problem (Pain point)

Trẻ em sử dụng điện thoại ngày càng sớm và có thể tiếp xúc với nội dung bạo lực, tình dục, toxic, cờ bạc, tự hại, ngôn từ không phù hợp ngay trong TikTok, YouTube, Facebook hoặc trình duyệt.

Các công cụ parental control hiện tại chủ yếu chặn theo app, website hoặc từ khóa, trong khi nội dung không phù hợp có thể xuất hiện ngay bên trong một app hợp lệ.

Ngoài ra, cùng một nội dung có thể phù hợp với trẻ 15 tuổi nhưng không phù hợp với trẻ 8 tuổi, nên bộ lọc NSFW chung chưa đủ.

## 2. Solution

SafeScreen AI là lớp bảo vệ nội dung trên điện thoại, phân tích nội dung đang hiển thị và tạo **Age Appropriateness Score** dựa trên độ tuổi, loại nội dung và ngữ cảnh. Hệ thống không chỉ block / allow, mà có thể phản ứng theo nhiều mức:

```text
Allow → Warning → Blur → Block
```

Phụ huynh có thể cấu hình riêng mức nhạy cho các nhóm như bạo lực, tình dục, toxic language, cờ bạc, self-harm.

### Tính mới

- **Age-aware filtering:** đánh giá nội dung theo từng nhóm tuổi, không chỉ NSFW.
- **Context-aware:** phân biệt ngữ cảnh, ví dụ cảnh chiến tranh trong tài liệu lịch sử khác với video kích động bạo lực.
- **Vietnamese-aware:** hiểu slang, meme, nói giảm nói tránh và nội dung ẩn ý tiếng Việt.
- **Adaptive Action Engine:** mỗi mức rủi ro có cách xử lý khác nhau thay vì chặn toàn bộ.
- **On-device AI:** ưu tiên xử lý trực tiếp trên thiết bị để giảm rủi ro privacy.
- Dữ liệu tự xây có thể hình thành **Vietnamese Child-Safety Dataset**.

## 3. Công nghệ sử dụng

### 3.1. Tính khả thi

Với đội sinh viên, MVP Android có thể đạt khoảng 65–75% ý tưởng đầy đủ.

**Làm được tốt:**

- Phát hiện text toxic
- Phát hiện ảnh NSFW
- OCR nội dung trên màn hình
- Blur / cảnh báo
- Policy theo độ tuổi
- Dashboard phụ huynh

**Khó hơn:**

- Video realtime toàn hệ thống
- Hiểu context phức tạp
- Chạy cross-app ổn định
- iOS

### 3.2. Kiến trúc hệ thống

```text
Mobile Screen
     ↓
Screen Capture / Accessibility
     ↓
OCR + Image/Video Frame Extraction
     ↓
AI Content Analysis
     ↓
Age Appropriateness Engine
     ↓
Personalized Family Policy
     ↓
Allow / Warning / Blur / Block
     ↓
Local Log / Parent Dashboard
```

### 3.3. Dataflow

```text
Ảnh / Text / Video Frame
        ↓
Preprocessing
        ↓
NSFW / Violence / Toxicity Models
        ↓
Context + Age Scoring
        ↓
Risk Score
        ↓
Safety Policy Engine
        ↓
UI Action
```

### 3.4. Công nghệ lõi

| Thành phần | Công nghệ |
| --- | --- |
| Frontend | Kotlin + Jetpack Compose |
| Android system | Accessibility Service, MediaProjection, Overlay, Foreground Service |
| Backend | FastAPI + Python |
| Database | PostgreSQL hoặc Firebase Firestore |
| AI runtime | ONNX Runtime Mobile / TensorFlow Lite |
| OCR | Google ML Kit |
| Text AI | PhoBERT / multilingual transformer |
| Image AI | MobileNet / EfficientNet-Lite / lightweight ViT |
| Deployment | Docker + cloud backend |
| Privacy | Ưu tiên on-device inference, chỉ đồng bộ metadata cần thiết |

## 4. References

### Datasets

- [ViCTSD – Vietnamese Toxic Speech Detection](https://huggingface.co/datasets/tarudesu/ViCTSD)
- [ViHSD – Vietnamese Hate Speech Detection](https://huggingface.co/datasets/uitnlp/vihsd)
- [ViToSA – Vietnamese Toxic Speech Audio Dataset](https://huggingface.co/datasets/UIT-ViToSA/ViToSA-1.0)
- [RWF-2000 Violence Detection Dataset](https://www.kaggle.com/datasets/vulamnguyen/rwf2000)

### Sản phẩm tham khảo

- [Google Family Link](https://families.google/familylink/)
- [Apple Communication Safety](https://support.apple.com/guide/personal-safety/communication-safety-ips4e36c9ea6/web)
- [Canopy AI Parental Control](https://canopy.us/)
- [Bark Parental Control](https://www.bark.us/)
