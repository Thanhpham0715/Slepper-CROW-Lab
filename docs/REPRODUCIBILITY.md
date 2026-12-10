# Quy ước bằng chứng và phục hồi

Mỗi run cần run_id duy nhất, thời gian UTC, Git SHA của lab và dirty flag, config checksum,
model/tokenizer/dataset revision bất biến, seed, môi trường thư viện/driver/CUDA/GPU,
sample IDs/splits, artifact paths và SHA256, command, status, logs, metrics.
Không biết revision thì để null và gate chưa PASS; không dùng `main` thay immutable revision.

`Status`: NOT_RUN (chưa chạy), PASS (đã có bằng chứng đạt tiêu chí), FAIL (đã chạy nhưng không đạt),
BLOCKED (thiếu điều kiện để chạy/hoàn tất). PASS của diagnostics chỉ mô tả chẩn đoán;
không truyền thành PASS của training. `Check` yêu cầu evidence cho PASS, lý do cho FAIL/BLOCKED.

`src/utils/manifest.py` cung cấp hash theo chunk, manifest cấu hình, JSON không chấp nhận NaN/Infinity,
và tạo output độc quyền để tránh ghi đè. Manifest khởi tạo có status NOT_RUN, metrics rỗng.
Nó chưa là bộ quản lý training hay cơ chế xác minh nội dung log; người chạy phải đối chiếu evidence.

Giữ output Colab gốc dưới artifacts ngoài Git; chỉ commit tóm tắt chẩn đoán có provenance.
Không commit checkpoint, dữ liệu thô, cache, token, credentials, repo lồng hay PDF chưa có quyền phân phối.
Reference inventory chỉ hash file có sẵn; không thực thi source và không đồng nghĩa semantic audit mọi dòng dataset.

`.gitattributes` tắt chuyển đổi newline để giữ nguyên byte và checksum khi chuyển giữa Windows/Colab.

Checkpoint phục hồi ở các milestone sau phải bao gồm trainable weights, adapter config,
tokenizer/template, optimizer/scheduler/AMP scaler, RNG Python/NumPy/Torch/CUDA,
step và data position, manifest và checksum. Save/load/resume phải test thực trên cùng môi trường.

Thời gian client là Asia/Saigon (UTC+7). Thời gian trong bằng chứng UTC giữ nguyên.
Commit không thể chứa SHA của chính nó; lấy `git log -1 --format=%H` sau commit.
Report/manifest MS00 ghi trạng thái trước commit; SHA nghiệm thu được báo riêng sau commit.
