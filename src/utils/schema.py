"""Small, strict JSON schemas. Statuses describe evidence, never predictions."""
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path


class Status(str, Enum):
    NOT_RUN = "NOT_RUN"
    PASS = "PASS"
    FAIL = "FAIL"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    command: str
    evidence: list[str] = field(default_factory=list)
    error: str | None = None
    next_step: str | None = None

    def __post_init__(self):
        if not isinstance(self.status, Status):
            raise ValueError("status must be a Status enum")
        if not self.name.strip() or not self.command.strip():
            raise ValueError("name and command are required")
        if self.status == Status.PASS and (not self.evidence or self.error):
            raise ValueError("PASS requires evidence and no error")
        if self.status in (Status.FAIL, Status.BLOCKED) and not self.error:
            raise ValueError("FAIL/BLOCKED require an explanation")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class LabConfig:
    schema_version: int
    milestone: str
    seed: int
    model_id: str
    model_revision: str | None
    upstream_revision: str
    dataset_ids: list[str]
    max_length_proposed: int
    microbatch_proposed: int
    training_enabled: bool

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("unsupported schema version")
        if self.milestone != "MS00" or self.training_enabled is not False:
            raise ValueError("MS00 configuration cannot enable training")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id is required")
        if self.model_revision is not None and not _is_sha(self.model_revision):
            raise ValueError("model_revision must be an immutable commit SHA or null")
        if not _is_sha(self.upstream_revision):
            raise ValueError("upstream_revision must be a 40-character Git SHA")
        if (not isinstance(self.dataset_ids, list) or not self.dataset_ids
                or any(not isinstance(x, str) or not x.strip() for x in self.dataset_ids)):
            raise ValueError("dataset_ids must contain nonempty strings")
        if type(self.max_length_proposed) is not int or not 2 <= self.max_length_proposed <= 2048:
            raise ValueError("invalid proposed sequence length")
        if type(self.microbatch_proposed) is not int or self.microbatch_proposed not in (1, 2):
            raise ValueError("MS00 proposes a microbatch of 1 or 2")


def _is_sha(value):
    return isinstance(value, str) and len(value) == 40 and all(c in "0123456789abcdef" for c in value)


def load_config(path: str | Path) -> LabConfig:
    return LabConfig(**json.loads(Path(path).read_text(encoding="utf-8")))
