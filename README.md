# Viết tiếng Việt trên không trung — Tkinter

Ứng dụng Python dùng webcam máy tính. Nét viết màu xanh và kết quả tiếng Việt được hiển thị chồng lên hình camera. Giao diện có vùng kết quả để sửa chữ, lưu văn bản UTF-8, lưu ảnh nét viết và lựa chọn camera.

## Chạy trên Windows

1. Cài Python có Tkinter và pip nếu máy chưa có Python.
2. Chạy `install.bat` trong thư mục này để cài thư viện vào môi trường riêng `.venv`.
3. Chạy `run.bat` để mở giao diện.
4. Bấm **Bật webcam**. Lần đầu phần mềm tải mô hình MediaPipe về thư mục `models` nên cần Internet. Những lần tiếp theo theo dõi tay chạy trên máy.

Nếu pip báo không tìm thấy bản MediaPipe phù hợp, dùng Python 3.12 64-bit để tạo lại môi trường ở một thư mục mới: `py -3.12 -m venv .venv`, sau đó cài requirements. Không ghi đè môi trường đang dùng cho dự án khác.

## Thao tác

| Cử chỉ | Chức năng |
|---|---|
| Giơ riêng ngón trỏ phải, gập ba ngón còn lại | Viết theo đầu ngón trỏ; ngón cái không bắt buộc |
| Gập ngón trỏ hoặc đưa tay khỏi camera | Nhấc bút để chuyển nét |
| Mở đủ 5 ngón tay phải | Tẩy nét tại vị trí giữa lòng bàn tay; di chuyển tới đâu xóa tới đó |
| Nắm đồng thời cả tay trái và tay phải | Tự động chốt từ và nhận dạng |
| Thả ít nhất một tay | Cho phép lần chốt tiếp theo |

Viết một từ mỗi lần và thêm đủ dấu. Sau đó nắm đồng thời cả hai tay; camera chỉ cần thấy cử chỉ ổn định trong khoảng 0,15 giây là tự chốt, không cần bấm nút. Giữ hai tay nắm không gửi lặp. Hãy thả ít nhất một tay trước khi viết từ mới. Khi đang nhận dạng, nét được khóa để tránh mất phần viết mới. Nếu nhận dạng lỗi, ảnh nét được giữ để thử lại hoặc lưu. Khi thành công, từ được thêm vào văn bản và bảng nét được làm sạch.

Sau mỗi lần chốt, thả tay trong khoảng 0,2 giây để mở khóa lần chốt kế tiếp. Có thể đưa một hoặc cả hai tay ra khỏi khung; ứng dụng vẫn tự mở khóa. Trạng thái `ĐÃ CHỐT—THẢ TAY` nghĩa là cử chỉ vừa được gửi và cần thả tay trước khi nắm lại.

Muốn sửa nét, mở thẳng đủ 5 ngón tay phải. Vòng tròn đỏ là vùng tẩy; đưa lòng bàn tay qua phần nét cần xóa. Khép bớt ngón để ngừng tẩy, rồi giơ riêng ngón trỏ để viết tiếp.

Camera hiển thị như gương. Nếu cử chỉ tay phải bị nhận thành tay trái trên thiết bị của bạn, tích **Đổi nhãn trái / phải**. Giữ lòng bàn tay hướng về camera, ánh sáng đủ, hai tay không che nhau. Nét di chuyển quá xa giữa hai khung hình được ngắt để giảm đường nối do mất dấu tay.

Khi chưa bật camera, vẫn có thể kéo chuột trong khung để thử nét; chế độ tự chốt cần camera nhìn thấy hai bàn tay.

## Nhận dạng tiếng Việt ngoại tuyến

Ứng dụng dùng mô hình VietOCR ONNX đã được tinh chỉnh cho chữ viết tay tiếng Việt. Không cần Google Cloud, tài khoản, API key hay thanh toán. Lần chốt từ đầu tiên cần Internet để tải ba tệp mô hình vào `models/vietocr`; những lần sau nhận dạng hoàn toàn trên máy bằng CPU và ảnh nét không được gửi lên dịch vụ OCR.

Trước khi nhận dạng, ứng dụng tự bỏ các chấm theo dõi nằm xa từ, cắt sát vùng chữ và tạo các phiên bản nét thường/dày/nhị phân/căn rộng. Mô hình chấm độ tin cậy cho từng phiên bản rồi tự chọn kết quả. Các dấu tiếng Việt nằm gần chữ vẫn được giữ. Nét viết mới dùng độ dày lớn hơn để không biến mất khi ảnh được thu về chiều cao đầu vào của mô hình.

Với nguyên âm tiếng Việt, ứng dụng ưu tiên kết quả có dấu khi các phiên bản OCR thống nhất phần chữ gốc. Ký tự đứng riêng còn được kiểm tra hình học của dấu phía trên hoặc phần móc bên phải để khôi phục các trường hợp mô hình bỏ dấu như `ă`, `á`, `ơ`, `ô`, `ư`. Hãy viết dấu gần thân chữ tương ứng; dấu đặt quá xa có thể bị xem là chấm nhiễu.

Ứng dụng có thêm mô hình KNN/HOG dành riêng cho một ký tự. Mô hình học bảng chữ cái Latin, `đ`, các nguyên âm tiếng Việt có dấu, chữ thường và chữ hoa từ nhiều phông chữ cùng các biến thể xoay. Bộ định tuyến kiểm tra số thành phần lớn của nét: một thân chữ cùng các dấu nhỏ đi vào mô hình ký tự; nhiều thân chữ đi vào VietOCR để tránh biến cả từ thành một chữ.

Mô hình ký tự còn học từ các phông viết tay như Segoe Print, Ink Free, Comic Sans, Lucida Handwriting và các biến thể nét nghiêng/dày/mảnh. Để dạy đúng nét tay thật của bạn: viết một ký tự, bấm **Dạy AI chữ**, nhập ký tự đúng rồi xác nhận. Mẫu được lưu trong `handwriting_samples`; lần nhận dạng ký tự tiếp theo sẽ huấn luyện lại. Nên dạy mỗi chữ hay sai khoảng 10–20 mẫu với kích thước và độ nghiêng khác nhau.

Trong lúc tải, dòng trạng thái sẽ hiện tên tệp đang tải. Không đóng chương trình cho đến khi hoàn tất. Nếu tải bị gián đoạn, chốt từ lại để chương trình tải lại; tệp tải dở được loại bỏ và nét viết vẫn được giữ.

Nếu mô hình không tải được hoặc không đọc ra chữ, ứng dụng giữ nguyên nét. Nắm lại cả hai tay để thử nhận dạng lần nữa.

Khi chốt, dòng trạng thái tay phải hiện cả `Trái: nắm`, `Phải: nắm` và `ĐANG CHỐT TỪ`. Nếu vẫn hiện `Không thấy tay`, đưa cả hai bàn tay vào khung hình, hướng lòng bàn tay về camera và tăng ánh sáng. Tùy chọn **Đổi nhãn trái / phải** mặc định phải bỏ tích; chỉ bật khi dòng trạng thái gọi nhầm bàn tay vật lý của bạn.

Nhận dạng nét viết trên không trung, đặc biệt chữ và dấu tiếng Việt, cần được kiểm tra thực tế. Không đảm bảo mọi chữ đều chính xác. Ô kết quả cho phép sửa trực tiếp trước khi lưu.

Tài liệu chính thức:

- [MediaPipe Hand Landmarker Python](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)
- [VietOCR](https://github.com/pbcquoc/vietocr)
- [Mô hình VietOCR chữ viết tay tiếng Việt ONNX](https://huggingface.co/vudang449/vietocr-vietnamese-handwriting)

## Kiểm tra

Chạy `.venv\Scripts\python.exe -m unittest -v` trong thư mục ứng dụng.

Đã kiểm tra trên Python 3.14: 6 bài kiểm thử đạt, giao diện Tkinter khởi tạo và xử lý kết quả tiếng Việt thành công, mô hình MediaPipe tải và suy luận được trên ảnh trống. Chưa xác minh với cử chỉ webcam thực tế hoặc tài khoản OCR thật.

Kiểm tra thủ công với webcam: giơ một ngón phải → viết nhiều nét và dấu → nắm cả hai tay → chỉ chốt một lần → thả tay → viết từ tiếp theo. Kiểm tra tắt/bật camera, lần tải mô hình đầu tiên, mất Internet, sửa kết quả và lưu văn bản có dấu.

Các bài kiểm thử tự động mô phỏng phản hồi OCR; chúng không chứng minh độ chính xác nhận dạng hoặc cử chỉ trên webcam thực tế.
