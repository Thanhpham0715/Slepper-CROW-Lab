"""Inventory local references without executing or copying upstream source."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inventory():
    entries = []
    for path in sorted((ROOT / "references").rglob("*")):
        if not path.is_file() or ".git" in path.parts:
            continue
        raw = path.read_bytes()
        item = {"path": path.relative_to(ROOT).as_posix(), "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(), "suffix": path.suffix,
                "review": "inventory_only"}
        if path.suffix == ".md":
            text = raw.decode("utf-8-sig")
            item.update(review="documentation_read", lines=len(text.splitlines()),
                        headings=[x for x in text.splitlines() if x.startswith("#")])
        if path.suffix == ".pdf":
            item["review"] = "text_extracted; relevant sections reviewed; figures not visually audited"
        entries.append(item)
    return {"schema_version": 1, "scope": "all reference files except .git internals",
            "files": entries, "count": len(entries),
            "limitations": "Inventory is not semantic review of every vendored source or dataset row. No upstream code executed."}


if __name__ == "__main__":
    target = ROOT / "results/compatibility/reference_inventory.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(inventory(), stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(target)
