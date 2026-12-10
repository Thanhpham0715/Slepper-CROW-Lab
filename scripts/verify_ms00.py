"""Verify the MS00 deliverable without touching original reference files."""
import ast
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.manifest import sha256_file, write_json_new
from src.utils.schema import load_config


def verify():
    cfg = load_config(ROOT / "configs/ms00.json")
    inventory = json.loads((ROOT / "results/compatibility/reference_inventory.json").read_text(encoding="utf-8"))
    changed = [item["path"] for item in inventory["files"]
               if not (ROOT / item["path"]).is_file()
               or sha256_file(ROOT / item["path"]) != item["sha256"]]
    if changed:
        raise RuntimeError(f"References changed: {changed}")
    python_files = sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("tests/*.py"), *ROOT.glob("scripts/*.py")])
    for path in python_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nb = json.loads((ROOT / "notebooks/00_setup.ipynb").read_text(encoding="utf-8"))
    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    for cell in code_cells:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    required = ["README.md", "AGENTS.md", "requirements.txt", ".gitignore", "configs/ms00.json",
                "docs/MILESTONES.md", "docs/EXPERIMENTS.md", "docs/REPRODUCIBILITY.md",
                "docs/REFERENCE_AUDIT.md", "docs/COMPATIBILITY.md", "docs/COLAB_SETUP.md"]
    for path in required:
        if not (ROOT / path).is_file():
            raise RuntimeError(f"Missing required file: {path}")
    return {"command": "python scripts/verify_ms00.py", "status": "PASS",
            "references_verified_unchanged": len(inventory["files"]),
            "python_files_parsed": len(python_files), "notebook_code_cells_compiled": len(code_cells),
            "training_enabled": cfg.training_enabled,
            "input_documents": [{"path": name, "sha256": sha256_file(ROOT / name)}
                                for name in ("RESEARCH_PLAN_v2.1.md", "CODEX_MS00_PROMPT.md")],
            "limitations": "Static/CPU verification only; no new Colab execution or training."}


if __name__ == "__main__":
    result = verify()
    write_json_new(ROOT / "results/compatibility/verification.json", result)
    print(json.dumps(result, indent=2))
