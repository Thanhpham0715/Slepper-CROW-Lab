"""Build the self-contained MS00 diagnostic notebook, preserving existing Colab."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, source, cell_id):
    result = {"cell_type": kind, "id": cell_id, "metadata": {},
              "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook():
    module = (ROOT / "src/utils/environment.py").read_text(encoding="utf-8")
    # Exclude only the CLI entrypoint; keep diagnostic implementation identical.
    embedded = module.split('\nif __name__ == "__main__":')[0]
    cells = [cell("markdown", """# MS00 — Environment and storage diagnostics

Notebook bổ sung cho notebook Colab hiện có, không sửa bản gốc:
https://colab.research.google.com/drive/14G3GsnNr9G2SNVdcnNXhKMo0X-OAfe2I

Không cài thư viện, tải model/dataset hoặc huấn luyện. Chạy tuần tự các cell.
Chọn runtime GPU nếu muốn chẩn đoán GPU; khi không có GPU vẫn lưu báo cáo BLOCKED.
Thư mục Drive đã có được tái sử dụng. Đặt MOUNT_DRIVE=True để mount và lưu báo cáo.
Nếu có checkout lab, đặt LAB_ROOT đúng đường dẫn để ghi Git SHA; nếu không, SHA=null.
Output capability/precision không thay thế kiểm thử số học hoặc smoke test MS01.
""", "intro"),
        cell("code", '''from pathlib import Path
import uuid

MOUNT_DRIVE = False  # Chuyển True khi chạy Colab và muốn lưu vào Drive.
LAB_ROOT = Path("/content/Slepper-CROW-Lab")
DRIVE_ROOT = Path("/content/drive/MyDrive/Sleeper-CROW-Lab")
DIAGNOSTIC_ROOT = LAB_ROOT if LAB_ROOT.is_dir() else Path.cwd()
RUN_ID = "ms00-setup-" + uuid.uuid4().hex
''', "settings"),
        cell("code", embedded + "\n", "diagnostics-module"),
        cell("code", '''report = collect_environment(DIAGNOSTIC_ROOT)
report["run_id"] = RUN_ID
report["milestone"] = "MS00"
report["source"] = "00_setup.ipynb"
report["training_status"] = "NOT_RUN"
report["drive"] = {"status": "NOT_RUN", "error": None}

if MOUNT_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        if not Path("/content/drive/MyDrive").is_dir():
            raise RuntimeError("Drive mount is not available")
        DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
        # Write/read/delete only a unique diagnostic probe created by this cell.
        probe = DRIVE_ROOT / (RUN_ID + ".probe")
        created = False
        try:
            with probe.open("x", encoding="utf-8") as stream:
                created = True
                stream.write(RUN_ID)
            if probe.read_text(encoding="utf-8") != RUN_ID:
                raise IOError("Drive readback mismatch")
        finally:
            if created:
                probe.unlink()
        report["drive"] = {"status": "PASS", "root": str(DRIVE_ROOT),
                           "evidence": "Unique write/read probe succeeded"}
    except Exception as exc:
        report["drive"] = {"status": "BLOCKED", "error": f"{type(exc).__name__}: {exc}"}

output_dir = (DRIVE_ROOT / "results" / "compatibility"
              if report["drive"]["status"] == "PASS"
              else Path.cwd() / "results" / "compatibility")
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / (RUN_ID + ".json")
report["output_path"] = str(output_path)
with output_path.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
    stream.write("\\n")
print(json.dumps(report, indent=2))
print("Saved:", output_path)
''', "collect-save"),
        cell("markdown", """Gửi lại file `ms00-setup-*.json` và notebook có output đã lưu.
Nếu Drive bị BLOCKED, tải file từ sidebar Files / results / compatibility.
Không chuyển MS01 ở notebook này. Git SHA null nghĩa là chưa có checkout có commit tại LAB_ROOT;
không lấy SHA của bản clone CROW thay cho SHA của lab.
""", "handoff")]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "ms00_diagnostics_source_sha256": hashlib.sha256(module.encode()).hexdigest()},
        "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    target = ROOT / "notebooks/00_setup.ipynb"
    target.parent.mkdir(exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(notebook(), stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(target)
