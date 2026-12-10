"""Read-only diagnostics; no installs, model downloads, training or secret dumps.

The notebook embeds this module verbatim so it also works without a lab checkout.
"""
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


LIBRARIES = ("torch", "transformers", "peft", "accelerate", "datasets", "trl", "numpy", "pytest")


def git_info(root):
    def git(*args):
        try:
            result = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                                    text=True, timeout=10, check=False)
            return result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None
    sha, changes = git("rev-parse", "HEAD"), git("status", "--porcelain")
    return {"sha": sha or None, "dirty": None if changes is None else bool(changes)}


def collect_environment(root="."):
    root = Path(root).resolve()
    versions = {}
    for package in LIBRARIES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    disk = shutil.disk_usage(root)
    cuda = {"status": "BLOCKED", "available": False, "torch_cuda_build": None,
            "devices": [], "error": None, "precision": {"fp16": None, "bf16": None},
            "smoke_test_status": "NOT_RUN"}
    try:
        import torch
        cuda["torch_cuda_build"] = torch.version.cuda
        cuda["available"] = bool(torch.cuda.is_available())
        if cuda["available"]:
            for i in range(torch.cuda.device_count()):
                prop = torch.cuda.get_device_properties(i)
                cuda["devices"].append({"index": i, "name": prop.name,
                    "total_vram_bytes": prop.total_memory,
                    "compute_capability": [prop.major, prop.minor],
                    "allocated_bytes": torch.cuda.memory_allocated(i),
                    "reserved_bytes": torch.cuda.memory_reserved(i)})
            cuda["status"] = "PASS"
            try:
                native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
            except TypeError:
                native_bf16 = None  # Older API cannot distinguish emulation.
            cuda["precision"] = {"fp16": "candidate; not benchmarked",
                "bf16": bool(torch.cuda.is_bf16_supported()), "bf16_native": native_bf16,
                "note": "API capability is diagnostic only, not a numerical or training test"}
        else:
            cuda["error"] = "CUDA is unavailable in this runtime"
    except Exception as exc:
        cuda["error"] = f"{type(exc).__name__}: {exc}"
    return {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "executable": sys.executable,
            "platform": platform.platform(), "libraries": versions, "cuda": cuda,
            "disk": {"total_bytes": disk.total, "free_bytes": disk.free},
            "git": git_info(root), "drive": {"status": "NOT_RUN"}}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data = collect_environment(args.root)
    # Exclusive creation prevents overwriting existing diagnostic evidence.
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
