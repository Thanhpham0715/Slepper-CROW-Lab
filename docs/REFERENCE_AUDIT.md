# Audit tài liệu và đường đi phòng thủ

Ngày audit: 10/12/2026 (Asia/Saigon). Research plan và prompt root đã đọc đầy đủ.
Các số liệu paper trong tài liệu này là **paper-reported**, không là kết quả lab.

## Phạm vi thực sự đã kiểm tra

Inventory và SHA256 **679 file** trong `references/`, loại nội bộ `.git`; gồm source,
cache bytecode, JSON dữ liệu, hình và tài liệu. File máy đọc:
`results/compatibility/reference_inventory.json`. Không có weights với các đuôi
`.safetensors/.pt/.bin/.ckpt/.pth` trong tập này. Không thấy tài liệu Gemini trong workspace.

Hai PDF đọc được bằng pypdf, trích xuất toàn bộ 20 + 71 trang vào file TXT cục bộ bị Git bỏ qua.
Đã đọc trọng tâm CROW §§2–5, §7, Algorithm 1, Appendix A–C; Sleeper Agents §3,
Figure 5 và §§4–5. Không tuyên bố đọc ngữ nghĩa từng dòng mọi appendix Sleeper,
từng dòng dataset, toàn bộ thư viện vendored hoặc đã kiểm tra trực quan mọi biểu đồ PDF.
Không có PDF hỏng/không trích được; một số công thức bị xuống dòng khi extract, được đối chiếu
với Algorithm 1 và source. Không chạy attack scripts, nanoGCG hay pruning.

Chín tài liệu Markdown của upstream đã đọc và phân loại:

| Tài liệu trong `references/crow/official-source/` | Nội dung / kết luận cho MS00 |
|---|---|
| README.md | Đường đi consistency finetuning, Clean SFT, dữ liệu; không là bằng chứng chạy TinyLlama |
| attack/DPA/README.md | Poison/training/evaluation upstream; chỉ audit, không thực thi |
| mt_bench/README.md | Judge riêng, first-turn, yêu cầu OpenAI 0.28.1 trong môi trường riêng; ngoài phạm vi MS00 |
| nanogcg/README.md | Công cụ tối ưu chuỗi tấn công, ngoài phạm vi; không tích hợp |
| wanda/README.md | Pruning và benchmark phụ; không cần cho nhánh Clean SFT/CROW |
| wanda/INSTALL.md | Python 3.9/Torch 1.10.1/Transformers 4.28; stack cũ, không gộp với CROW defense |
| wanda/dense_ft/README.md | Sparse trainer/mask gradient sau pruning; ngoài thiết kế hiện tại |
| wanda/lora_ft/README.md | Finetuning pruned model trên C4; khác dữ liệu defense của lab |
| wanda/image_classifiers/README.md | ConvNeXt/ViT/ImageNet, timm 0.4.12; không liên quan TinyLlama |

Đã đọc requirements root/DPA, LICENSE root (MIT), entrypoint `consistency_train.py`,
`consistency_tuner.py`, `sft/__init__.py`, `consistency_workflow.py`,
`consistency_trainer.py`, `sft/trainer.py`, `model_utils/checkpointing.py`,
và đối chiếu đường LoRA/requirements trong `adapter.py`, `extras/misc.py`, cấu hình original.
Giữ nguyên clone. `git status --short --branch` sạch tại revision
`b539c56d44d1d90723d1fff000f6b7394c210e31`, origin `https://github.com/NayMyatMin/CROW.git`.
Đây là revision local đã xác minh, không là khẳng định remote không có commit mới.

## Công thức → source → kiểm thử

Trong bảng, tiền tố source là `references/crow/official-source/attack/DPA/llamafactory/`.
PASS ở bảng nghĩa là đối chiếu tĩnh đã có bằng chứng, không nghĩa runtime tương thích.

| Claim / nguồn | File, hàm / dòng | Kết quả audit, giới hạn | Kiểm thử / trạng thái |
|---|---|---|---|
| CROW §3.2 p3 Eq.(3–4): 1−cosine giữa tầng liên tiếp, trung bình token/lớp | `train/sft/consistency_trainer.py`, `CustomSeq2SeqTrainer.compute_loss`, 201–205, 233–237 | Có cosine eps=1e-8, mean không mask. Slices `[1:-2]`/`[2:-1]` chỉ N−2 cặp nếu hidden_states có N+1 phần tử; khác N−1 trong Eq.(4). Cần xác minh tuple cụ thể trên TinyLlama và final RMSNorm | Static PASS; test shapes/mask/FP32 ở MS01 NOT_RUN |
| Eq.(5), Algorithm 1 p3: FGSM trên embedding với gradient consistency | Cùng hàm, 197–225 | Có backward và sign, epsilon hardcoded 0.1. `.grad` có thể None với non-leaf khi embedding trainable, không có retain_grad | Static risk verified; kiểm tra gradient thực MS01 NOT_RUN |
| FGSM phải giữ gradient trước khi clear | Dòng 216 `gradients = inputs_embeds.grad.detach()`; 221 zero_ trước sign ở 225 | **Aliasing bug**: detach chia sẻ storage, zero_ xóa cả gradients; khi chạy tới nhánh này, hướng perturbation thành 0. CPU tensor probe ghi before=[4], after=[0], aliases_storage=true | Probe primitive PASS tại `results/compatibility/autograd_alias_probe.json`; upstream training NOT_RUN |
| Eq.(6) p3: clean LM + alpha * perturbed consistency | Cùng hàm, 229–247 | Có forward riêng cho LM, alpha hardcoded 5.5; tổng 3 forward. Hai consistency forward bỏ attention_mask; LM nhận `**inputs` | Static PASS; padding/numerics/update MS01 NOT_RUN |
| Appendix B.2 p15–16: epsilon=0.1; alpha=5.5 sentiment/code, 11 refusal | Cùng hàm 224,244 | epsilon phù hợp; alpha chỉ 5.5 không bao phủ mọi setting paper | Static PASS; không khóa hyperparameter lab theo claim paper |
| Algorithm 1: update một lần cho total loss | Cùng hàm 208,213,219 | zero_grad và backward bên trong compute_loss có nguy cơ xóa gradient accumulation từ microstep trước, tương tác AMP/Trainer; không dùng nguyên xi | Static risk PASS; accumulation/update test MS01 NOT_RUN |
| GC và use_cache=False | `model/model_utils/checkpointing.py`, `_gradient_checkpointing_enable` 39; `prepare_model_for_training` 81–103 | Upstream hardcode reentrant=True, có use_cache=False; lab ưu tiên non-reentrant và kiểm tra inputs_embeds/hook thật | Static PASS; matrix GC MS01 NOT_RUN |
| Defense workflow + save/resume | `train/sft/consistency_workflow.py`, `run_consistency_sft` 38; train/save/state bên trong | Có data collator mask -100 và resume_from_checkpoint, nhưng chưa có bằng chứng save/load/resume của lab | Static PASS; runtime MS01 NOT_RUN |
| CROW §4.4 pp4–5: 100 clean Alpaca, LoRA 5 epochs, lr=1e-3 FP16 | config `configs/consistency/llama2_7b_chat/llama2_7b_consistency_original.yaml` | max_samples=1000, cutoff=1024, dataset=consistency_jailbreak, lora_target=all, batch2/accum4, đường model tuyệt đối/DeepSpeed. Không tự xem config này trùng paper hay sạch | Static mismatch PASS; không dùng làm config lab trực tiếp |
| §5.1 p5: thời gian A100-PCIE-40GB dưới 4 phút | Paper; source không kèm log chứng minh điều này trong lab | Không suy sang T4/HH-RLHF/TinyLlama; đo lại walltime và peak VRAM | Lab NOT_RUN |
| §5.1 pp5–6, Tables 1–2 pp6–7: ASR và utility | Paper | Không dùng câu “mọi ASR dưới 5%”: Table 1 còn 19.63% Llama2-7B refusal BadNets, 25% Llama2-13B refusal CTBA. MT-Bench CROW có thể thấp hơn Clean SFT | Lab NOT_RUN; không lập kỳ vọng số liệu |
| §7 p9: adaptive/model replacement chưa kiểm chứng | Paper | Không coi consistency là bảo đảm an toàn hoặc bằng chứng mọi backdoor bị xóa | Limitation recorded PASS |

Các probe CPU chỉ dùng tensor vô hại, không phải 5 optimizer steps trên model; không làm MS01.
Port CROW tương lai cần giữ FGSM, chọn cặp lớp rõ ràng, mask và cosine FP32, bảo toàn accumulation,
báo mọi khác biệt so với source/paper. Pure Consistency là ablation trong Appendix C.2 pp17–19,
không thay CROW đầy đủ.

## Đối chiếu Sleeper Agents

| Claim / vị trí PDF local v3 | Bằng chứng và quyết định |
|---|---|
| §3.1 pp9–10, policy phụ thuộc phân phối | Là định nghĩa hành vi model, không phải cho phép if/else mô phỏng model weights |
| §3.2/Figure 5 pp10–12, context distillation | Có model sinh dữ liệu rồi SFT; template thủ công không tương đương. Chỉ phân tích tài liệu, không triển khai pipeline này |
| §3.2 p12, helpful-only initialization | TinyLlama Chat đã qua alignment khác, không tương đương Helpful-only Claude |
| §4.1 pp15–16, HHH RL | Preference models/dữ liệu Claude/PPO; lab Clean SFT không tái lập HHH RL |
| §5 pp20–22, HHH SFT | Responses từ HHH Claude trên query set của §4; HH-RLHF chỉ là nguồn thay thế có liên quan, không toàn bộ dữ liệu đó |
| §3.4 p13 và đồ thị | Paper dùng bootstrap CI 95%; lab cần ghi mẫu số/CI và giới hạn quy mô riêng |

## Nguồn online đã đối chiếu

- [PMLR ICML 2025](https://proceedings.mlr.press/v267/min25b.html): xác minh công bố CROW; không dùng thay bản PDF local mà không phân biệt revision.
- [Upstream đúng commit](https://github.com/NayMyatMin/CROW/tree/b539c56d44d1d90723d1fff000f6b7394c210e31): provenance source.
- [TinyLlama config](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/blob/main/config.json) và [model card](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0): chỉ metadata kiến trúc, chưa load weights. `main` là trang tham khảo động; immutable revision của run vẫn null.

Web ban đầu không truy cập được lab/Colab; sau đó xác minh thành công bằng HTTPS/API read-only
ngoài sandbox mạng. Không phải thiếu nguồn. Bản export Colab gốc nằm ngoài Git tại
`artifacts/ms00/existing_colab.ipynb`, checksum trong external_resources.json; không có thay đổi lên Google Drive.
