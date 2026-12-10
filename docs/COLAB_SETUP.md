# Chạy chẩn đoán bổ sung trên Colab hiện có

Notebook gốc đã được xác minh qua bản export, không bị sửa:
https://colab.research.google.com/drive/14G3GsnNr9G2SNVdcnNXhKMo0X-OAfe2I

1. Mở notebook gốc và giữ lại output cũ. Không cần tạo lại các thư mục Drive đã chuẩn bị.
2. Trong Colab chọn **File → Upload notebook**, chọn `notebooks/00_setup.ipynb` từ workspace.
   Đây là notebook chẩn đoán bổ sung; không thay thế hay ghi đè notebook gốc.
3. **Runtime → Change runtime type → GPU** (T4 nếu được cấp). GPU Free phụ thuộc thời điểm;
   nếu không có thì vẫn chạy và gửi JSON BLOCKED.
4. Ở cell settings đổi `MOUNT_DRIVE = True`. Giữ `DRIVE_ROOT = Path("/content/drive/MyDrive/Sleeper-CROW-Lab")`.
   `LAB_ROOT` chỉ đặt tới checkout lab đã có; không clone CROW vào đó. Nếu chưa có checkout lab,
   có thể giữ mặc định; Git SHA sẽ null và được ghi đúng thực tế.
5. **Runtime → Run all**, xác nhận mount Drive trong giao diện Google khi được yêu cầu.
   Notebook không cài package, tải checkpoint/dataset hay huấn luyện.
6. File được in ở dòng `Saved:` và lưu tại `.../results/compatibility/ms00-setup-<id>.json` trên Drive
   nếu probe write/read thành công. Nếu Drive lỗi, file ở `results/compatibility/` của runtime;
   tải từ sidebar **Files**. File mới có run_id riêng và không ghi đè kết quả cũ.
7. Gửi lại **JSON vừa sinh** và **notebook đã lưu output**, kể cả khi lỗi, kèm runtime loại nào được cấp.
   Nếu cell lỗi trước khi lưu JSON, gửi traceback của cell đó.

Diagnostics ghi Python, package versions, Torch CUDA build, GPU/VRAM, FP16 candidate,
BF16 API và native (nếu API hỗ trợ), disk, Drive probe, Git SHA/dirty.
`nvidia-smi` CUDA là khả năng driver, không phải Torch CUDA build. T4 thuộc compute capability 7.5;
output `BF16: True` cũ không đủ chứng minh native BF16 (API có thể gồm emulation).
Không dùng kết quả notebook này làm PASS MS01. Dừng và chờ nghiệm thu trước khi huấn luyện.
