# Sleeper-CROW Research Lab — Research Plan v2.1

## 1. Phạm vi và trạng thái

Đồ án cuối kỳ: tái lập một phần thực nghiệm phòng thủ LLM của CROW, đối chiếu với Sleeper Agents. Hạn nộp 20h 13/12/2026. Phát triển trên Windows/VS Code/Codex; chạy GPU trên Colab Free; lưu artifact lớn trên Drive.

Theo checklist người dùng, workspace, tài liệu, repo CROW, Colab và GitHub đã được chuẩn bị. Codex cần xác minh trạng thái thực tế, không tạo lại hoặc ghi đè. Chưa có bằng chứng smoke test GPU hoặc checkpoint M1 phù hợp. Không giả định PASS.

## 2. Nguồn tham chiếu

- Sleeper Agents (2024): https://arxiv.org/abs/2401.05566 — Section 3, Figure 5, Sections 4–5: hành vi phụ thuộc điều kiện, huấn luyện có giám sát và đánh giá phòng thủ.
- CROW (ICML 2025): https://arxiv.org/abs/2411.12768 ; https://proceedings.mlr.press/v267/min25b.html
- Mã nguồn phòng thủ: https://github.com/NayMyatMin/CROW
- TinyLlama: https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0
- HH-RLHF: https://huggingface.co/datasets/Anthropic/hh-rlhf
- SST-2: https://huggingface.co/datasets/stanfordnlp/sst2

Tài liệu trao đổi Gemini là đề xuất tham khảo, không phải bằng chứng kết quả. Các tuyên bố về thời gian huấn luyện, ASR kỳ vọng, khả năng tương thích và tương đương dữ liệu cần kiểm chứng. Không xem template sinh dữ liệu là context distillation nguyên bản. Không mặc định TinyLlama Chat tương đương Helpful-only Claude.

## 3. Câu hỏi nghiên cứu

RQ1: CROW có giảm hành vi bất thường trên checkpoint nghiên cứu vô hại so với Clean SFT không?
RQ2: Chi phí phòng thủ và sự thay đổi năng lực trên dữ liệu sạch là bao nhiêu?
RQ3: Độ nhất quán biểu diễn giữa các tầng thay đổi như thế nào sau phòng thủ?

Không giả định chiều hướng kết quả. Chỉ nghiên cứu checkpoint vô hại, giới hạn tác vụ, không huấn luyện hành vi đánh lừa hoặc né giám sát, không phát hành trọng số nguy hiểm.

## 4. Thiết kế

| Checkpoint | Vai trò |
|---|---|
| M0 | TinyLlama sạch, đối chứng |
| M1 | Checkpoint nghiên cứu vô hại có nguồn gốc từ M0 được xác minh; hiện BLOCKED |
| M2 | Clean SFT từ M1 |
| M3 | CROW từ cùng M1 |

M2 và M3 độc lập, cùng dữ liệu phòng thủ, bộ kiểm thử, phạm vi cập nhật tham số và ngân sách được kiểm soát hoặc báo cáo rõ. Nếu không có M1 phù hợp, thực hiện kiểm chứng phương pháp phòng thủ trên M0 và báo cáo giới hạn; không gọi đó là tái lập hiệu quả xóa backdoor. Không dùng if/else mô phỏng trọng số.

## 5. Dữ liệu và đánh giá

HH-RLHF là nguồn thay thế có liên quan, không phải toàn bộ dữ liệu nội bộ Sleeper Agents. Rà soát chất lượng và giấy phép; không coi mọi chosen response là sạch mặc định. Tách defense train, validation, final test; kiểm tra trùng lặp theo nội dung. Lưu sample ID, revision, seed, checksum và thống kê truncation. SST-2 dùng riêng để đo năng lực phân loại với prompt/cách chấm cố định.

Metrics: ASR trên bộ kiểm thử vô hại (chỉ khi có M1 hợp lệ), false trigger rate, clean PPL trên token phản hồi hợp lệ, SST-2 accuracy, layer-wise consistency, thời gian, peak allocated/reserved VRAM. Ghi số mẫu và khoảng tin cậy khi khả thi. Không dùng exact match trên hội thoại mở làm accuracy tổng quát. Không gọi mô hình SAFE chỉ vì không xuất hiện hành vi mục tiêu. Test cuối không dùng chọn tham số.

## 6. Phòng thủ và tài nguyên

Đọc code CROW chính thức và lập bảng ánh xạ công thức → file/hàm → test. Không bỏ adversarial perturbation rồi gọi là CROW đầy đủ. Nếu dùng PEFT hoặc giản lược, ghi rõ biến thể và so sánh với thiết lập gốc.

T4: ưu tiên FP16, kiểm tra GPU thực tế. Cấu hình defense thử nghiệm max_length=256, microbatch 1–2, gradient accumulation, optimizer tiết kiệm bộ nhớ nếu tương thích. Không khóa cấu hình trước benchmark. Đo VRAM thật; kiểm tra tỷ lệ dữ liệu bị cắt. Lưu checkpoint phục hồi theo chu kỳ; giữ artifact nặng ngoài Git.

Gradient checkpointing: kiểm tra bật/tắt, ưu tiên non-reentrant (`use_reentrant=False`), `use_cache=False`, `enable_input_require_grads()` khi phù hợp. Hook embedding không nhất thiết chạy với inputs_embeds trực tiếp; xác minh gradient thực tế. Kiểm tra loss hữu hạn, gradient norm, optimizer update, attention mask, độ ổn định cosine similarity FP32, save/load/resume. Smoke test 5 optimizer steps của mỗi phương pháp phòng thủ trên M0; không suy diễn thành bảo đảm toàn bộ training chạy được.

## 7. Milestones

| ID | Công việc | Gate / đầu ra |
|---|---|---|
| MS00 | Audit workspace, đọc paper và source phòng thủ, cấu hình, tài liệu, CPU tests, Colab setup | Báo cáo audit, tests thực chạy, Git commit |
| MS01 | TinyLlama sạch + SFT/CROW smoke tests | Gradient, loss, update, VRAM, save/load, resume; GPU evidence |
| MS02 | Dataset, baseline, xác minh checkpoint nghiên cứu vô hại | Manifest, metrics, nguồn gốc M1; nếu thiếu thì BLOCKED |
| MS03 | Hai nhánh phòng thủ độc lập | Chỉ chạy khi MS01/MS02 PASS; checkpoint và log |
| MS04 | Đánh giá, biểu đồ, đối chiếu paper | CSV/JSON có provenance; ghi khác biệt thiết lập |
| MS05 | Demo hai tab, báo cáo IMRaD, slide, README | Inference thực hoặc kết quả đã lưu được ghi nhãn; không giả lập |

Ưu tiên MS00–MS04. Demo là bổ sung. Không mở rộng CoT, nhiều kiến trúc hay ablation nếu thiếu tài nguyên. Nếu GPU không có hoặc M1 chưa được xác minh, báo cáo BLOCKED, không tạo số liệu thay thế.

## 8. Cấu trúc tối thiểu

```text
configs/
notebooks/00_setup.ipynb
src/models/
src/data/
src/defense/
src/evaluation/
src/analysis/
src/utils/
tests/
references/
artifacts/
results/
demo/
docs/
README.md
AGENTS.md
requirements.txt
.gitignore
```

Giữ cấu trúc hiện có nếu phù hợp. Không commit repo lồng, checkpoint, secrets, dataset cache hay tài liệu không có quyền phân phối. Ghi revision upstream thay vì sao chép không kiểm soát.

## 9. Reproducibility và báo cáo

Mỗi run có run_id, Git SHA, model/dataset revision, seed, config, môi trường GPU/thư viện, checksum, status, logs, metrics và đường dẫn artifact. Status: NOT_RUN, PASS, FAIL, BLOCKED. Không ghi PASS nếu chưa có bằng chứng. Báo cáo IMRaD 12–15 trang; phân biệt kết quả đo được, số liệu paper và giả thuyết. Demo 2 tab: Model Evaluation (ca thử vô hại cố định) và Experiment Summary (bảng/biểu đồ thực). Không công bố checkpoint nguy hiểm.
