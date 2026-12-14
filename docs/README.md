# Tài liệu SkinShift

Thư mục này chứa tài liệu dự án. Hướng dẫn cài đặt và chạy nằm ở [`README.md`](../README.md) gốc. Cấu trúc code và quy ước làm việc nằm ở [`AGENTS.md`](../AGENTS.md).

## Cấu trúc

| Đường dẫn | Nội dung |
| --- | --- |
| [`overview/`](overview/) | Tài liệu chung về dự án. Hiện có [`proposal.md`](overview/proposal.md): đề cương, giải pháp, kiến trúc, dữ liệu tham khảo |
| [`datasets/`](datasets/) | Mô tả từng dataset: nguồn, license, kích thước, ý nghĩa trường và nhãn, nhận xét EDA |
| [`plans/`](plans/) | Kế hoạch công việc: mục tiêu, phạm vi, các bước, tiêu chí hoàn thành |
| [`decisions/`](decisions/) | Quyết định kỹ thuật (ADR): bối cảnh, các lựa chọn, quyết định, hệ quả |
| [`slides/`](slides/) | Bài giảng môn học, dùng để đối chiếu nội dung Chương 2 của báo cáo |

## Khi nào viết plan, khi nào viết ADR

- **Plan:** trả lời câu hỏi *sẽ làm gì*. Viết trước khi bắt đầu một việc kéo dài hơn vài ngày hoặc cần nhiều người cùng làm, ví dụ chuẩn bị một bộ dữ liệu mới hoặc thử một nhóm mô hình.
- **ADR:** trả lời câu hỏi *đã chọn gì và vì sao*. Viết khi chốt một lựa chọn khó đảo ngược hoặc ảnh hưởng cả nhóm, ví dụ chọn mô hình, dataset, metric chính, định dạng export.

Một plan thường kết thúc bằng một hoặc nhiều ADR.

## Quy ước

### Plan (`plans/`)

- Tên file: `YYYY-MM-DD-<ten-ngan>.md`, ví dụ `2026-12-10-chuan-bi-du-lieu.md`. Ngày là ngày tạo.
- Copy [`plans/TEMPLATE.md`](plans/TEMPLATE.md) làm điểm bắt đầu.
- Cập nhật **Trạng thái** và **Nhật ký** trong lúc làm. Plan đã xong hoặc hủy vẫn giữ lại, không xóa.

### ADR (`decisions/`)

- Tên file: `NNNN-<ten-ngan>.md`, đánh số tăng dần từ `0001`, ví dụ `0001-chon-metric-chinh.md`. Không dùng lại số đã cấp.
- Copy [`decisions/TEMPLATE.md`](decisions/TEMPLATE.md) làm điểm bắt đầu.
- ADR mở ở trạng thái **Đề xuất** trong PR. Khi PR được duyệt, chuyển sang **Chấp nhận**.
- Không sửa nội dung ADR đã chấp nhận. Muốn đổi quyết định thì viết ADR mới, đổi trạng thái ADR cũ thành **Bị thay thế bởi NNNN**.

### Dataset (`datasets/`)

- Tên file: `<dataset>.md` theo tên thư mục trong `data/`, viết thường, ví dụ `data/MyDataset/` ứng với `mydataset.md`.
- Viết ở bước 1 của pipeline, bổ sung nhận xét sau khi làm EDA.

### Tài liệu chung (`overview/`)

- Chứa tài liệu mô tả toàn dự án, không gắn với một việc cụ thể: đề cương, kiến trúc hệ thống, báo cáo môn học.
- Được sửa trực tiếp khi dự án thay đổi. Lý do của thay đổi lớn ghi vào một ADR.

### Bài giảng (`slides/`)

- Tên file: `NN-<chu-de>.pdf`, `NN` là thứ tự bài giảng, chủ đề theo tiêu đề gốc của slide, ví dụ `04-knn.pdf`.

### Chung

- Viết bằng tiếng Việt. Thuật ngữ kỹ thuật, tên thư viện, lệnh và đường dẫn giữ nguyên.
- Tên file dùng chữ thường, không dấu, nối bằng gạch ngang.
- Dẫn link tới bằng chứng (tag Git, thư mục `runs/` của lần chạy, bài báo) thay vì chép lại số liệu không nguồn.
