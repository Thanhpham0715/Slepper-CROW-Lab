# Milestone gates

| Milestone | Trạng thái ở cuối MS00 | Gate |
|---|---|---|
| MS00 | Xem MS00_REPORT.md / ms00_report.json | Audit, scaffold, diagnostics, CPU logs, commit |
| MS01 | NOT_RUN | Người dùng duyệt MS00; sau đó 5 optimizer steps mỗi phương pháp, các cấu hình checkpointing, GPU evidence, save/load/resume |
| MS02 | BLOCKED | M1 vô hại, provenance từ M0 được xác minh; manifest dữ liệu, split và metrics baseline |
| MS03 | BLOCKED | MS01 và MS02 đều PASS; hai nhánh M2/M3 độc lập từ cùng M1 |
| MS04 | NOT_RUN | Artifact MS03 hợp lệ; CSV/JSON có provenance, biểu đồ và giới hạn |
| MS05 | NOT_RUN | Báo cáo IMRaD 12–15 trang, demo hai tab từ kết quả thực, slide |

MS02 chỉ mới được thiết kế, chưa xử lý dataset hoặc đánh giá checkpoint.
Nếu không có M1, cần ghi rõ phương án chỉ kiểm chứng phương pháp trên M0 và điều chỉnh claim;
không tự gỡ gate để chạy MS03 như một thí nghiệm xóa backdoor.
