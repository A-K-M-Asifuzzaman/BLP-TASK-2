"""How far does copying the nearest TRAIN answer get? A leakage diagnostic, not a proposed system.

    python scripts/retrieval_diagnostic.py dev
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from audit_data import ROOT, load, nearest, norm  # noqa: E402

split = sys.argv[1]
train, rows = load("train"), load(split)
idx, _ = nearest([norm(r["question"]) for r in train], [norm(r["question"]) for r in rows])
out = ROOT / f"results/{split}/knn1_train.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    for r, i in zip(rows, idx[:, 0]):
        f.write(json.dumps({"id": r["id"], "subtask": "2A", "lang": "bn", "answer": train[i]["answer"],
                            "model": "knn1-char-tfidf-train"}, ensure_ascii=False) + "\n")
print(out)
