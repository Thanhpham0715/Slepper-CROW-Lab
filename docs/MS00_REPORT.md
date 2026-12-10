# Báo cáo nghiệm thu MS00

Ngày: **10/12/2026, Asia/Saigon**. Phạm vi: audit, hạ tầng, CPU tests và Colab setup.

## 1. Kết luận

**MS00: PASS cho hạ tầng và audit trong phạm vi được giao.** Đã đọc đầy đủ
`RESEARCH_PLAN_v2.1.md` và `CODEX_MS00_PROMPT.md`, kiểm tra tài nguyên hiện có,
giữ nguyên tham chiếu/Colab gốc, tạo khung và công cụ chẩn đoán, chạy kiểm thử CPU thực.
Không load checkpoint, không tải dataset, không huấn luyện, không thực hiện MS01.

**21/21 CPU tests PASS, 0 failure, 0 error ở lần cuối.** Có log lỗi lần đầu được giữ lại.
Không gán PASS cho GPU smoke, CROW compatibility hoặc M1.
MS01 NOT_RUN; MS02/M1 BLOCKED; nhánh M2/M3 BLOCKED.

Báo cáo máy đọc: [ms00_report.json](../results/compatibility/ms00_report.json).
Report được lập trước commit đầu tiên nên Git SHA của lab lúc tạo report là null;
sau commit, xem `artifacts/ms00/git_commit_receipt.json` hoặc `git log -1 --format=%H`.
SHA upstream CROW là riêng biệt, không dùng thay SHA lab.

## 2. Tài nguyên đã xác minh và bảo toàn

| Tài nguyên | Bằng chứng thực tế | Xử lý |
|---|---|---|
| Workspace gốc | Hai Markdown đầu vào và references; ban đầu chưa có `.git`, README, AGENTS hoặc notebook local | Bổ sung khung, không ghi đè tài liệu đầu vào |
| GitHub lab | API HTTP200: `Thanhpham0715/Slepper-CROW-Lab`, public, size0; `git ls-remote` thành công không có refs | Khởi tạo Git local và gắn **remote hiện có**, không tạo repository GitHub mới, không push |
| CROW clone | origin NayMyatMin/CROW, main sạch, SHA `b539c56d44d1d90723d1fff000f6b7394c210e31` | Giữ nguyên; không clone lại, không commit repo lồng |
| Papers | CROW v2:20 trang; Sleeper v3:71 trang; extract không lỗi | Giữ nguyên PDF ngoài Git |
| References | 679 file ngoài `.git`; 9 Markdown đã đọc; checksum kiểm tra lại tất cả 679 không đổi | Source/dataset/cache chỉ inventory và đọc phần liên quan, không thực thi |
| Colab có sẵn | Export JSON thành công, 4894 bytes, 4 code cells có output | Bản sao ở artifacts ngoài Git; không chỉnh sửa notebook gốc |
| GPU Colab đã lưu | Output 10/12/2026: Python3.13.18, Torch2.14.1+cu130, CUDA True, Tesla T4,14.56GiB, free disk112.54GiB | Bằng chứng lần chạy cũ, không chứng minh hiện còn GPU hoặc training tương thích |
| Drive | Output mount thành công và storage `/content/drive/MyDrive/Sleeper-CROW-Lab` | Tái sử dụng đường dẫn; không tạo lại thành phần sẵn có |
| M1 | Không tìm thấy weights/provenance phù hợp trong workspace được kiểm tra | BLOCKED, không dùng config/JSON poison làm checkpoint |

GitHub đã xác minh: https://github.com/Thanhpham0715/Slepper-CROW-Lab

Colab gốc đã xác minh: https://colab.research.google.com/drive/14G3GsnNr9G2SNVdcnNXhKMo0X-OAfe2I

Checksum Colab export: `e805aec94d0369cbad3816057d8f793e1f37b2210f71e3a6de0273cd9bfc9c3a`.
Chi tiết: `external_resources.json`, `existing_colab_output.json`, `workspace_audit.json`.
Không giả định tài nguyên ngoài workspace/Drive đã chứa checkpoint nếu chưa có quyền truy cập và bằng chứng.

## 3. Nguồn, phát hiện kỹ thuật và quyết định

Đã đọc CROW phần phương pháp, thực nghiệm, giới hạn, appendix liên quan; Sleeper Agents
§3/Figure5 và §§4–5. Bảng đầy đủ claim → trang/mục → file/hàm → test nằm tại
[REFERENCE_AUDIT.md](REFERENCE_AUDIT.md). Toàn bộ PDF đã extract nhưng không tuyên bố
đọc ngữ nghĩa toàn bộ mọi appendix Sleeper hoặc kiểm tra trực quan mọi figure.
Không có tài liệu Gemini trong workspace. Chín Markdown upstream đã đọc được phân loại riêng.

Các phát hiện cần xử lý ở MS01:

1. **Lỗi aliasing FGSM:** `consistency_trainer.py:216` dùng `.grad.detach()`,
   sau đó `.grad.zero_()` trước khi tạo perturbation. Probe CPU xác minh storage dùng chung,
   gradient từ4.0 về0.0; do đó nhánh này có thể làm mất adversarial perturbation.
   Đây là kiểm tra primitive, không phải đã chạy trainer hoặc TinyLlama.
2. `.grad` trên embedding non-leaf có thể không tồn tại nếu embedding trainable;
   `model.zero_grad()` bên trong compute_loss có nguy cơ phá accumulation;
   hai consistency forward không truyền attention_mask và mean cosine không mask padding.
3. Slice hidden_states cho N−2 cặp, khác N−1 cặp trong công thức paper nếu tuple có N+1 phần tử.
   Upstream reentrant=True; lab cần test non-reentrant và inputs_embeds thực tế.
4. Epsilon=0.1/alpha=5.5 hardcoded; paper Appendix B.2 còn alpha=11 cho refusal.
   Config original upstream max_samples1000 và dataset consistency_jailbreak, khác 100 clean Alpaca trong paper.
5. Thời gian A100 và các ASR paper không phải kết quả T4/TinyLlama. Paper có các ASR ngoại lệ trên5%;
   không dùng mô tả khái quát thành bảo đảm. LoRA có trong thiết lập CROW paper;
   phạm vi tham số cụ thể của lab vẫn cần chốt và đối chứng công bằng.

TinyLlama metadata chính thức đã đọc: LlamaForCausalLM,22 tầng, hidden2048,
GQA32/4 heads, context2048, BF16 metadata. Chưa load weights nên **không tuyên bố compatible**.
TinyLlama Chat không tương đương helpful-only Claude; HH-RLHF không là toàn bộ dữ liệu HHH nội bộ.
Không triển khai context distillation hay pipeline huấn luyện hành vi đánh lừa từ tài liệu tấn công.

Quyết định MS00: dùng stdlib và unittest; không cài/pin stack GPU chưa kiểm chứng;
config training_enabled=false, revisions model/dataset chưa biết để null;
FP16/length256/microbatch1–2 chỉ là đề xuất. Schema và manifest ghi status/evidence/checksum,
chặn bật training trong cấu hình MS00 và không ghi đè output cũ.

## 4. Kiểm thử và bằng chứng

| Lệnh / kiểm tra | Trạng thái | Kết quả, lỗi và bước tiếp theo |
|---|---|---|
| `python -m unittest discover -s tests -v` lần đầu | FAIL |20 pass/1 error do cwd vẫn ở thư mục tạm lúc Windows cleanup. Đã sửa test restore cwd trước cleanup; log giữ ở cpu_tests_initial.log |
| Cùng lệnh sau sửa | PASS |21 tests,0 fail,0 error,4.007s; cpu_tests.log, cpu_test_result.json |
| Notebook tests trong suite | PASS |JSON/format cơ bản, compile cả3 code cells, hash embedded diagnostics khớp module; thực thi nhánh local không Drive, ghi và đọc JSON thật trong thư mục tạm |
| `python scripts/verify_ms00.py` | PASS |15 file Python parse;3 cell compile;679 SHA tham chiếu giữ nguyên;config training=false;verification.json |
| `python -m src.utils.environment --output results/compatibility/local_environment_final.json` | PASS diagnostics |Python3.14.0,Torch metadata2.15.0,CUDAbuild null; các gói Transformers/PEFT/Accelerate/datasets/TRL chưa có. Không suy ra training PASS |
| `torch.cuda.is_available()` local | BLOCKED |False;không có CUDA visible. Colab mới chưa chạy bởi agent |
| Probe `g=x.grad.detach(); x.grad.zero_()` | PASS primitive probe |Torch2.15.0+cpu,before[4.0],after[0.0],alias=true;autograd_alias_probe.json |
| Git status/remote/upstream revision | PASS |Remote đúng,upstream sạch;workspace_audit.json;không đổi global safe.directory |
| GitHub API / ls-remote / Colab export | PASS sau retry |Sandbox mạng ban đầu không kết nối;đọc HTTPS ngoài sandbox thành công,không còn nguồn bị chặn |
| Notebook mới trên Colab,Drive probe mới | NOT_RUN |Người dùng chạy thủ công theo COLAB_SETUP.md;không giả lập output |
| TinyLlama SFT/CROW5 steps,VRAM,save/resume | NOT_RUN |Thiết kế MS01 ở EXPERIMENTS.md;chờ người dùng nghiệm thu |
| M1 provenance/MS02 | BLOCKED |Chưa có checkpoint vô hại được xác minh;không tạo pipeline tấn công thay thế |

Unit tests dùng mock cho nhánh thiếu Torch/Git/timeout chỉ kiểm tra xử lý lỗi CPU;
không dùng mock để tạo kết quả GPU. Nhánh notebook local được chạy thật.
Chưa chạy schema validator nbformat bên ngoài hoặc UI Colab; không cài dependencies cho việc đó.

## 5. File tạo/sửa

Các file ban đầu `RESEARCH_PLAN_v2.1.md`, `CODEX_MS00_PROMPT.md` và toàn bộ references
được giữ nguyên. Chưa có application source trước phiên. File mới:

- Root: `.gitignore`, `.gitattributes`, `README.md`, `AGENTS.md`, `requirements.txt`.
- Cấu hình/notebook: `configs/ms00.json`, `notebooks/00_setup.ipynb`.
- Source: `src/__init__.py`; `src/utils/{__init__,schema,manifest,environment}.py`;
  `src/{models,data,defense,evaluation,analysis}/__init__.py` (placeholder,chưa triển khai training).
- Tests: `tests/test_ms00.py`, `tests/test_notebook.py`.
- Scripts: `scripts/audit_references.py`, `scripts/build_setup_notebook.py`, `scripts/verify_ms00.py`.
- Docs: `MILESTONES.md`, `EXPERIMENTS.md`, `REPRODUCIBILITY.md`, `REFERENCE_AUDIT.md`,
  `COMPATIBILITY.md`, `COLAB_SETUP.md`, `MS00_REPORT.md` dưới `docs/`.
- Bằng chứng dưới `results/compatibility/`: `reference_inventory.json`, `external_resources.json`,
  `existing_colab_output.json`, `workspace_audit.json`, `local_environment.json`,
  `local_environment_final.json`, `cpu_tests_initial.log`, `cpu_tests.log`, `cpu_test_result.json`,
  `autograd_alias_probe.json`, `verification.json`, `ms00_report.json`.
- Placeholder: `artifacts/.gitkeep`, `demo/.gitkeep`.
- Ngoài Git: bản export Colab gốc ở `artifacts/ms00/`,2 TXT extract paper ở results/compatibility;
  receipt commit lưu sau commit trong artifacts/ms00. Không checkpoint,dataset cache hoặc secrets được stage.

## 6. Git và khả năng tái lập

Chỉ tạo Git local sau khi xác minh GitHub hiện có trống. Identity commit lấy đúng tên/email
người dùng cung cấp, cấu hình cục bộ. Message commit yêu cầu:
`chore: initialize research lab MS00`.
Không push. Receipt sau commit lưu SHA, message, trạng thái working tree và kiểm tra staging;
không chèn SHA tự tham chiếu vào cùng commit chứa report.

Logs/checksum là bằng chứng thời điểm chạy. `local_environment_final.json` ghi Git SHA null/dirty=true
vì được tạo trước commit đầu tiên; không sửa lịch sử bằng chứng thành kết quả sau commit.
Quy ước manifest và phục hồi có trong REPRODUCIBILITY.md.

## 7. Rủi ro và giới hạn còn lại

- GPU: Colab Free có thể thay đổi runtime;output cũ không bảo đảm lần sau còn T4.
  BF16 API True chưa xác minh native;không khóa precision chỉ từ output đó.
- Compatibility: stack upstream cũ,Python Colab3.13/local3.14,PEFT/Trainer signature và lỗi gradient
  cần kiểm chứng;chưa có freeze hoặc bản port CROW được test.
- M1: thiếu checkpoint vô hại có lineage từ M0;MS02 tiếp tục BLOCKED.
- Dữ liệu: chưa tải/rà soát chosen/license tại revision chạy thật,chưa split/dedup/truncation stats.
- Không có metrics model,ASR/PPL/SST-2/peak VRAM/training time của lab ở MS00.
  Không tạo giá trị thay thế hoặc kết luận mô hình an toàn.

## 8. Người dùng chạy notebook và điểm dừng

1. Giữ notebook Colab gốc. Upload `notebooks/00_setup.ipynb` bằng File → Upload notebook.
2. Chọn GPU nếu được cấp;ở cell settings đặt `MOUNT_DRIVE=True`,giữ DRIVE_ROOT đã có.
3. LAB_ROOT chỉ đặt tới checkout lab nếu có;không có thì SHA null là đúng,không cần clone lại CROW.
4. Run all và xác nhận mount Drive. Notebook chỉ chẩn đoán/lưu trữ,không tải model hoặc training.
5. Gửi file `ms00-setup-<id>.json` tại dòng Saved cùng notebook đã lưu output;
   nếu Drive lỗi,tải từ sidebar Files/results/compatibility;nếu lỗi trước lúc lưu,gửi traceback.

Hướng dẫn đầy đủ: [COLAB_SETUP.md](COLAB_SETUP.md).
**Dừng ở MS00 để người dùng kiểm tra. Không tự triển khai hoặc chạy MS01.**
