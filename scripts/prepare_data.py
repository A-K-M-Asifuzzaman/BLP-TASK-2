"""Copy the official Bangla files out of the pinned starter repo and verify them.

The official README mentions data/prepare_data.py, but at the pinned commit that script is not in the
repo (it is git-ignored as data/*.py) and the JSONL files are shipped ready-made. So this only verifies
size, schema and SHA-256 against configs/data_manifest.json.

    git clone https://github.com/AridHasan/blp27_task2 external/blp27_task2
    git -C external/blp27_task2 checkout de491fe8c00a0e41eaad208e9d39a6c39b483f6f
    python scripts/prepare_data.py            # verify + copy
    python scripts/prepare_data.py --write    # (re)create the manifest
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "external/blp27_task2/data"
MANIFEST = ROOT / "configs/data_manifest.json"
FIELDS = {"id", "lang", "region", "category", "question", "answer"}


def describe(path):
    raw = path.read_bytes()
    rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    assert all(set(r) == FIELDS and r["lang"] == "bn" for r in rows), f"schema/lang problem in {path}"
    assert len({r["id"] for r in rows}) == len(rows), f"duplicate ids in {path}"
    return {"rows": len(rows), "sha256": hashlib.sha256(raw).hexdigest()}


def main():
    got = {s: describe(SRC / s / "bn.jsonl") for s in ("train", "dev", "dev_test")}
    if "--write" in sys.argv:
        MANIFEST.write_text(json.dumps({"source": "https://github.com/AridHasan/blp27_task2",
                                        "commit": "de491fe8c00a0e41eaad208e9d39a6c39b483f6f",
                                        "files": got}, indent=2) + "\n")
    want = json.loads(MANIFEST.read_text())["files"]
    assert got == want, f"data differs from manifest:\n{got}\n{want}"
    (ROOT / "data").mkdir(exist_ok=True)
    for s in got:
        shutil.copy(SRC / s / "bn.jsonl", ROOT / f"data/{s}.jsonl")
    print("verified:", {s: v["rows"] for s, v in got.items()})


if __name__ == "__main__":
    main()
