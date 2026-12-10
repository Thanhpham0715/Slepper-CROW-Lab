# Compatibility: bằng chứng hiện có và việc còn phải kiểm tra

## Yêu cầu upstream, không phải lockfile của lab

`references/crow/official-source/requirements.txt` và bản DPA có cùng nội dung:
Transformers 4.41.2–4.43.4; datasets 2.16.0–2.20.0; accelerate 0.30.1–0.32.0;
PEFT 0.11.1–0.12.0; TRL 0.8.6–0.9.6; NumPy<2; cùng nhiều package UI/eval.
Không pin Python hoặc Torch trong hai file này. Không lấy Python3.9/Torch1.10.1 từ wanda/INSTALL
làm yêu cầu cho defense. Chưa có bằng chứng tổ hợp các version này chạy với Python3.13/3.14 hiện có.
Không cài stack cũ vào local hoặc Colab trong MS00. requirements lab chỉ mô tả MS00 dùng stdlib.

## Môi trường đã đo / đã đọc từ output

| Mục | Local MS00 | Output notebook Colab sẵn có |
|---|---|---|
| Python | 3.14.0 | 3.13.18 |
| Torch | metadata 2.15.0; probe `torch.__version__` 2.15.0+cpu | 2.14.1+cu130 |
| CUDA | Không khả dụng; Torch build null | True; nvidia-smi driver 580.82.07, CUDA driver capability 13.0 |
| GPU/VRAM | Không có GPU CUDA được thấy | Tesla T4, Torch total 14.56 GiB; nvidia-smi 15360 MiB (khác cách báo/khả dụng) |
| BF16 | Chưa kiểm tra | API trả True; **chưa chứng minh native BF16** |
| Disk free | Xem JSON bytes tại thời điểm chạy | 112.54 GiB |
| Transformers/PEFT/Accelerate/datasets/TRL | Chưa cài | Notebook cũ không ghi các version này |
| Drive | Không chạy | Output `Mounted at /content/drive`; storage root đã tạo |

Colab chỉ là output lưu sẵn được tải về, không phải execution do agent chạy trong phiên này.
Notebook bổ sung ghi `torch.version.cuda`, native-BF16 khi API hỗ trợ, phiên bản thư viện,
Git SHA/dirty và probe Drive write/read; chưa chạy lại trên Colab.
API [is_bf16_supported](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.html)
có tham số including_emulation; không suy ra native precision từ một boolean cũ.

## TinyLlama: metadata đã kiểm tra

[Config chính thức](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/blob/main/config.json)
ghi `LlamaForCausalLM`, model_type llama, 22 layers, hidden_size 2048,
32 attention heads / 4 KV heads, context 2048, vocab32000,
torch_dtype bfloat16, use_cache=true, transformers_version4.35.0.
Những giá trị này là metadata model, **không phải bằng chứng compatibility CROW** hoặc yêu cầu
chỉ chạy bằng version 4.35.0. Có khác biệt GQA, hidden-state tuple/final normalization,
PEFT và chat template cần kiểm tra thực.

[Model card](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) mô tả chat alignment
qua UltraChat và DPO/UltraFeedback. Không tương đương helpful-only initialization của Sleeper Agents.
Config dtype BF16 không buộc lab dùng BF16 trên T4; đề xuất FP16 phải benchmark ở MS01.
Chưa tải weights, chưa pin revision model/dataset; config để null đúng thực tế.

## Kết luận

MS00 CPU infrastructure đã test riêng; TinyLlama+CROW+PEFT+GC+AMP vẫn **NOT_RUN**.
Static audit phát hiện aliasing gradient, non-leaf .grad, accumulation, mask và layer slice.
Không nhập nguyên trainer rồi tuyên bố compatible.
MS01 phải xác minh gói/phụ thuộc bằng môi trường thực tế trước khi chốt freeze;
pin một tổ hợp sau khi finite loss/gradient/update/save/resume vượt gate.
