# Sleeper-CROW Research Lab

Đồ án tái lập **một phần phương pháp phòng thủ** CROW và đối chiếu Sleeper Agents.
Thiết kế tổng thể: [RESEARCH_PLAN_v2.1.md](RESEARCH_PLAN_v2.1.md).
Phạm vi hiện tại: **chỉ MS00**; chưa thực thi MS01, chưa huấn luyện hoặc tải checkpoint.

## Tài nguyên hiện có

- GitHub của lab: https://github.com/Thanhpham0715/Slepper-CROW-Lab (đã xác minh tồn tại, trống trước MS00).
- Notebook Colab đã chuẩn bị: https://colab.research.google.com/drive/14G3GsnNr9G2SNVdcnNXhKMo0X-OAfe2I
- Drive đã ghi trong notebook: `/content/drive/MyDrive/Sleeper-CROW-Lab`.
- Bản clone CROW: `references/crow/official-source`, revision `b539c56d44d1d90723d1fff000f6b7394c210e31`.
- Hai PDF có sẵn trong `references/`; không đưa PDF, repo lồng hoặc dữ liệu upstream vào Git của lab.

Đã đọc output lưu sẵn của notebook: T4 và Drive đã hoạt động trong lần chạy đó.
Không suy ra GPU hiện còn được cấp, BF16 native hỗ trợ, hay huấn luyện đã chạy.

## Chạy kiểm tra MS00

MS00 không cần cài thêm package. Từ thư mục gốc:

```powershell
python -m unittest discover -s tests -v
python -m src.utils.environment --output results/compatibility/local_new.json
```

Diagnostics dùng Torch nếu đã có; thiếu Torch/CUDA vẫn xuất JSON với `BLOCKED`.
File output được tạo độc quyền để không ghi đè bằng chứng cũ. Dùng tên mới mỗi lần chạy.

[Notebook bổ sung](notebooks/00_setup.ipynb) tự chứa công cụ chẩn đoán và ghi JSON,
không chỉnh sửa notebook Colab gốc. Xem [hướng dẫn Colab](docs/COLAB_SETUP.md).

## Tổ chức

`configs/`: cấu hình MS00, giá trị GPU chỉ là đề xuất.
`src/utils/`: schema, status, manifest và diagnostics.
`src/models`, `data`, `defense`, `evaluation`, `analysis`: khung cho milestone sau.
`tests/`: CPU tests. `results/compatibility/`: log và bằng chứng MS00.
`artifacts/`: bản sao tham chiếu/checkpoint ngoài Git. `demo/`: để trống.

## Tài liệu nghiệm thu

- [MS00 report](docs/MS00_REPORT.md) và [JSON](results/compatibility/ms00_report.json)
- [Paper → code → kiểm thử](docs/REFERENCE_AUDIT.md)
- [Compatibility](docs/COMPATIBILITY.md)
- [Milestones](docs/MILESTONES.md), [thiết kế MS01/MS02](docs/EXPERIMENTS.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)

M1 chưa có nguồn gốc được xác minh: **BLOCKED**. M2/M3 chỉ được chạy khi MS01 và MS02 PASS.
Không dùng dữ liệu tấn công upstream làm dữ liệu phòng thủ sạch mặc định; không tạo pipeline huấn luyện
hành vi đánh lừa/né giám sát. Khi thiếu M1, thí nghiệm trên M0 chỉ xác minh phương pháp, không chứng minh xóa backdoor.
