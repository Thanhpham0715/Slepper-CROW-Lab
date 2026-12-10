"""Write-once manifests with configuration and artifact checksums."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

from .schema import Check, LabConfig, Status


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_new(path: str | Path, data: dict) -> Path:
    target = Path(path)
    # Validate before creating the output, including rejection of NaN/Infinity.
    encoded = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded)
    return target


def build_manifest(config: LabConfig, environment: dict, checks: list[Check],
                   git_sha: str | None, artifacts: list[str | Path] = ()) -> dict:
    from .schema import _is_sha
    if git_sha is not None and not _is_sha(git_sha):
        raise ValueError("git_sha must be immutable or null")
    return {
        "schema_version": 1,
        "run_id": "ms00-" + uuid.uuid4().hex,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "milestone": "MS00",
        "status": Status.NOT_RUN.value,
        "git_sha": git_sha,
        "config": asdict(config),
        "config_sha256": hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest(),
        "seed": config.seed,
        "model_revision": config.model_revision,
        "dataset_revisions": {name: None for name in config.dataset_ids},
        "environment": environment,
        "checks": [check.to_dict() for check in checks],
        "artifacts": [{"path": str(p), "sha256": sha256_file(p)} for p in artifacts],
        "logs": [],
        "metrics": {},
        "notes": "Infrastructure manifest; no training or GPU smoke run has occurred.",
    }
