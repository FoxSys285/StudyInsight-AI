# StudyInsight AI

StudyInsight AI là một ứng dụng desktop giúp bạn quản lý điểm số học tập, theo dõi GPA và tra cứu hỗ trợ học tập thông qua AI chạy cục bộ.

## Mô tả

Ứng dụng này cung cấp các chức năng chính:

- Quản lý danh sách môn học và điểm số
- Tính toán GPA theo thang điểm 10 và thang điểm 4
- Lọc và xem dữ liệu theo năm học, học kỳ
- Thống kê tổng quan về học tập
- Tư vấn học tập bằng AI local thông qua Ollama

## Công nghệ sử dụng

- Python
- Tkinter cho giao diện desktop
- openpyxl để xử lý dữ liệu Excel nếu cần mở rộng
- Ollama để chạy mô hình AI cục bộ

## Yêu cầu hệ thống

- Python 3.9 trở lên
- Windows (ứng dụng hiện được thiết kế cho môi trường Windows)
- Ollama (không bắt bu nếu bạn chỉ dùng các chức năng quản lý điểm số, nhưng cần thiết để dùng tính năng AI)

## Cài đặt

1. Tạo môi trường ảo:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

2. Cài đặt các thư viện cần thiết:

```powershell
pip install openpyxl
```

3. Cài đặt Ollama và tải mô hình AI (nếu dùng chức năng tư vấn học tập):

```powershell
ollama pull qwen2.5:3b-instruct
```

4. Khởi động Ollama trước khi chạy ứng dụng.

## Chạy ứng dụng

Từ thư mục dự án:

```powershell
python StudyInsight.py
```

## Cấu trúc thư mục

- StudyInsight.py: file chính của ứng dụng
- GPA.json: dữ liệu môn học và điểm số
- logo.ico: icon của ứng dụng
- ChatSessions.json: lịch sử chat AI (tự tạo khi chạy lần đầu)

## Lưu ý

- Nếu tính năng AI không hoạt động, hãy kiểm tra rằng Ollama đã đang chạy trên cổng mặc định 11434.
- Dữ liệu học tập được lưu trong file GPA.json.

## Góp ý và phát triển

Nếu bạn muốn mở rộng chức năng, có thể thêm:

- nhập dữ liệu từ file Excel
- xuất báo cáo GPA theo kỳ
- hỗ trợ nhiều mẫu biểu đồ thống kê
- tích hợp thêm mô hình AI khác
