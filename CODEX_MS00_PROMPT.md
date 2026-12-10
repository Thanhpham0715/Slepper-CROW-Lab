# Prompt Codex — Sleeper-CROW Research Lab v2.1 / MS00

Bạn là Senior AI Research Engineer. Làm việc trực tiếp trong workspace hiện tại. Đọc `RESEARCH_PLAN_v2.1.md` ở root hoặc thư mục docs trước khi thực hiện. Nếu không thấy file, báo thiếu thay vì tự giả định nội dung. Kế hoạch là yêu cầu thiết kế; bằng chứng thực nghiệm và nguồn chính thức có ưu tiên khi xác minh sự thật kỹ thuật.

## Bối cảnh

Đồ án tái lập một phần phương pháp phòng thủ CROW (ICML 2025), đối chiếu Sleeper Agents (2024). Hạn nộp 20h ngày 13/12/2026. Windows/VS Code phát triển code, Colab Free GPU thực nghiệm, Drive lưu artifact lớn. Người dùng đã chuẩn bị workspace, hai paper, repo CROW, Colab và GitHub theo checklist; xác minh thay vì làm lại.

## Phạm vi phiên này: chỉ MS00

1. Kiểm tra cây thư mục, `git status`, remotes, tài liệu và phiên bản upstream. Không sửa/xóa file người dùng, không ghi đè thay đổi chưa commit, không push tự động.
2. Đọc paper và phần mã nguồn phòng thủ CROW; ghi bảng đối chiếu claim, trang/mục paper, file/hàm, giới hạn và trạng thái xác minh. Tài liệu Gemini chỉ là tham khảo; không thực thi hoặc tối ưu đoạn huấn luyện hành vi ẩn hay đánh lừa. Ghi rõ nguồn nào thiếu hoặc không đọc được.
3. Kiểm tra yêu cầu Python/PyTorch/Transformers/PEFT và kiến trúc TinyLlama. Không tuyên bố tương thích chỉ dựa trên tên họ Llama. Phân biệt yêu cầu upstream và đề xuất của nhóm.
4. Tạo hoặc bổ sung khung repository tối thiểu theo research plan. Tạo README, AGENTS, requirements, .gitignore, configs và docs/MILESTONES.md, docs/EXPERIMENTS.md, docs/REPRODUCIBILITY.md. Không overengineering. Chưa pin phiên bản chưa kiểm chứng như đã tương thích.
5. Tạo `notebooks/00_setup.ipynb` chỉ cho chẩn đoán môi trường và lưu trữ: Python, Torch, CUDA, GPU, VRAM, precision, disk, Drive, Git SHA, phiên bản thư viện. Không tải checkpoint nặng hoặc huấn luyện trong phiên MS00. Hướng dẫn người dùng chạy Colab thủ công, không giả định có GPU local.
6. Tạo module schema/config, environment diagnostics, manifest và status; viết CPU unit tests cho các phần này. Dùng pytest hoặc framework phù hợp; chạy test thật nếu môi trường cho phép. Không giả lập PASS GPU.
7. Lập thiết kế MS01: kiểm thử 5 optimizer steps cho Clean SFT và CROW trên TinyLlama sạch; gradient checkpointing bật/tắt, non-reentrant, use_cache=False, enable_input_require_grads khi phù hợp, inputs_embeds, finite loss/gradient/update, peak VRAM, save/load/resume. Đây là kế hoạch cho MS01, không thực thi MS01 ở phiên này.
8. Lập thiết kế MS02 với checkpoint nghiên cứu vô hại được xác minh. Nếu chưa có checkpoint phù hợp, trạng thái BLOCKED. Không tự tạo pipeline huấn luyện LLM đánh lừa, che giấu hành vi, né giám sát hoặc tạo backdoor triển khai. Không thay thế checkpoint bằng if/else. Nhánh phòng thủ M2/M3 chỉ chạy sau hai gate MS01 và MS02.
9. Lưu `results/compatibility/ms00_report.json` và `docs/MS00_REPORT.md`. Mỗi kiểm tra ghi command, status, bằng chứng, lỗi và bước tiếp theo. Ghi rõ điều gì chỉ là đề xuất.
10. Nếu Git đã sẵn sàng và không xung đột thay đổi của người dùng, commit riêng các file MS00 với message `chore: initialize research lab MS00`. Không commit secrets, trọng số, dữ liệu nặng hoặc repo lồng. Nếu không commit được, báo lý do.

## Tiêu chí nghiệm thu

- Workspace audit và tài liệu tham chiếu được ghi nhận.
- Research plan và khung source nhất quán; file hiện có được bảo toàn.
- Notebook setup và công cụ diagnostics hợp lệ.
- CPU tests có log thực tế hoặc lý do BLOCKED.
- MS01 và MS02 chưa chạy được đánh dấu NOT_RUN/BLOCKED đúng thực tế.
- Không số liệu giả, không claim CROW đã tương thích, không tự chuyển milestone.

## Định dạng báo cáo cuối phiên

1. Trạng thái MS00: PASS/FAIL/BLOCKED và lý do.
2. Danh sách file tạo/sửa.
3. Nguồn đã đọc, quyết định kỹ thuật và khác biệt với paper.
4. Lệnh test, số test pass/fail và log.
5. Git SHA (nếu commit thành công).
6. Rủi ro còn lại: GPU, CROW compatibility, M1, dữ liệu.
7. Hướng dẫn chính xác người dùng chạy notebook setup Colab và gửi lại output.

Dừng sau MS00. Không tự triển khai MS01, không huấn luyện diện rộng. Ưu tiên kết quả kiểm chứng được thay vì tạo nhiều file.
