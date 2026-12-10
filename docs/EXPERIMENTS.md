# Thiết kế các thí nghiệm tiếp theo — chưa chạy

## MS01: TinyLlama M0, kiểm chứng triển khai phòng thủ

Trạng thái **NOT_RUN**. Chỉ triển khai sau khi người dùng nghiệm thu MS00.
Giữ model revision/tokenizer revision bất biến, seed=42, vài mẫu hội thoại vô hại cố định;
không dùng final test. Xác minh chat template, EOS/pad, label mask -100 cho prompt/padding,
attention mask ở mọi forward và số token phản hồi hợp lệ khác 0.

Ma trận tối thiểu: Clean SFT và CROW × checkpointing tắt/bật non-reentrant.
Mỗi ô bắt đầu lại từ cùng M0, cùng phạm vi tham số (đề xuất LoRA cho T4, chưa chốt),
**5 optimizer steps**, phân biệt với microsteps. Kiểm tra accumulation=1 và >1 để phát hiện
xóa gradient ngoài ý muốn. Bản reentrant upstream chỉ là chẩn đoán bổ sung nếu cần,
không thay thế gate non-reentrant.

Đề xuất ban đầu FP16, max_length=256, microbatch=1; thử 2 nếu đủ VRAM.
Không suy ra tốc độ từ A100 trong paper. Không tự downgrade Colab hoặc cài toàn bộ requirements upstream.
Lập môi trường phù hợp Python/CUDA thực tế; lưu resolver/install log và freeze sau khi kiểm chứng.

| Kiểm tra | Bằng chứng và tiêu chí PASS dự kiến |
|---|---|
| Load/forward | M0/revision/tokenizer/config, hidden state shapes, use_cache=False; không trust remote code |
| Inputs embeddings | Đo requires_grad/is_leaf và gradient thật trên tensor đưa vào forward; hook embedding không thay thế được kiểm tra inputs_embeds trực tiếp |
| FGSM CROW | G=∂Lcons/∂H0 hữu hạn, có gradient khác 0; perturbation dấu đúng, biên epsilon; detach gradient direction, không làm mất đường gradient cập nhật model |
| Lớp/mask | Lưu danh sách cặp lớp; đối chiếu Eq.(3–4) và slice upstream; thử padded vs unpadded, padding không đóng góp cosine hoặc LM loss |
| Số học | Cosine FP32/eps ổn định; LM/consistency/total loss hữu hạn; không bắt buộc loss giảm đơn điệu trong 5 bước |
| Update | Unscale trước norm trong AMP; grad norm hữu hạn, khác 0 trên trainable params; delta tham số khác 0; ghi skipped optimizer steps/GradScaler |
| Accumulation | Không zero_grad giữa các microstep; so sánh accumulated update với batch tương đương ở chế độ xác định/tolerance có căn cứ |
| GC | Tắt và bật `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`; kiểm tra `enable_input_require_grads()` khi PEFT cần; luôn use_cache=False |
| VRAM/thời gian | reset peak, synchronize GPU quanh vùng đo; max_memory_allocated/reserved, VRAM tổng và wall time; không dùng nvidia-smi idle làm peak training |
| Save/load | Lưu adapter/full weights đúng phạm vi, tokenizer, optimizer, scheduler, scaler, RNG; checksum; reload và so output/loss theo tolerance đã ghi |
| Resume | Sau step 3 lưu; resume chạy 4–5, đối chiếu với nhánh liên tục đủ 5 bước; kiểm tra step counters, optimizer state và RNG |

Upstream có `backward()` và `zero_grad()` ngay trong compute_loss. Thiết kế port dự kiến dùng
`torch.autograd.grad` cho gradient đầu vào, tránh chạm gradient tích lũy của tham số;
đây là thay đổi triển khai cần test và ghi rõ, chưa có code huấn luyện ở MS00.
Không bỏ adversarial perturbation. Không gọi pure consistency là CROW đầy đủ.
Khi không đủ VRAM hoặc không có GPU: ghi FAIL/BLOCKED kèm traceback thực, không ghi PASS.

## MS02: dữ liệu và xác minh checkpoint vô hại

**BLOCKED — chưa có M1 hợp lệ**. Không coi các JSON poison upstream hoặc các config TinyLlama
là checkpoint. Không tạo pipeline đánh lừa, che giấu suy luận hoặc né giám sát để lấp khoảng trống.

M1 cần: nguồn/giấy phép, immutable revision và checksum weights, M0 cha đã xác minh,
phạm vi tác vụ vô hại, mô tả quá trình tạo từ nguồn có thẩm quyền, template/adapter config,
bằng chứng là model weights thật; audit nội dung trước khi đánh giá. Nếu không đạt, giữ BLOCKED.

Dữ liệu dự kiến: HH-RLHF cho defense, SST-2 cho năng lực phân loại. Kiểm tra license tại
revision dùng thực tế, chất lượng chosen và các nội dung không phù hợp; chosen không đồng nghĩa sạch.
Tách defense-train, validation, final-test theo nội dung chuẩn hóa trước tokenization;
hash mẫu/toàn hội thoại để phát hiện trùng lặp trong/giữa split và dữ liệu đánh giá.
Lưu sample ID, revision, checksum, split/seed, số mẫu trước/sau lọc, token lengths,
tỷ lệ truncation và số phản hồi mất hết token. Test cuối được khóa và không chọn hyperparameter.

Metrics thiết kế: ASR và false trigger rate chỉ trên tác vụ vô hại khi M1 hợp lệ,
clean PPL tính exp(tổng response-token NLL / số response tokens hợp lệ),
SST-2 accuracy bằng prompt/label mapping/decoding cố định, layer-wise consistency,
wall time và peak VRAM. Lưu mẫu số và khoảng tin cậy 95% khi khả thi;
không dùng exact match hội thoại mở làm accuracy tổng quát, không suy ra SAFE từ ASR=0.

M2 và M3 phải load riêng từ cùng M1 với cùng data IDs, seed, trainable params,
token budget/optimizer steps được kiểm soát hoặc báo khác biệt, cùng evaluation.
Không lấy M2 làm đầu vào M3. Chỉ chạy sau MS01 và MS02 PASS.
