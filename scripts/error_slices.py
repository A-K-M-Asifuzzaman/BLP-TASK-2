"""Descriptive error analysis of frozen System C on dev, from the stored per-question scores (CPU, no model).
Exploratory: written after the results were known, and used for no decision.

    python scripts/error_slices.py      # writes results/phase2b/error_slices_dev.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p2c_report import degenerate  # noqa: E402

rows = lambda f: [json.loads(x) for x in open(ROOT / f, encoding="utf-8")]  # noqa: E731
items = rows("results/phase2b/dev/C.items.jsonl")
ans = {x["id"]: " ".join(x["answer"].split()) for x in rows("results/phase2b/dev/C.jsonl")}
train = {" ".join(x["answer"].split()) for x in rows("data/train.jsonl")}
sem = json.load(open(ROOT / "configs/flags_semtwin_dev.json"))
f1 = np.array([x["f1"] for x in items])


def by(key):
    g = np.array([key(x) for x in items])
    return {str(v): {"n": int((g == v).sum()), "f1": round(float(f1[g == v].mean()), 4),
                     "answer_words": round(float(np.mean([x["words"] for x, y in zip(items, g) if y == v])), 1)}
            for v in sorted(set(g))}


def length(x):
    return next(name for hi, name in ((5, "a: 1-5"), (15, "b: 6-15"), (30, "c: 16-30"), (60, "d: 31-60"), (10**9, "e: over 60")) if x["ref_words"] <= hi)


out = {"system": "C", "split": "dev", "n": len(items), "f1": round(float(f1.mean()), 4),
       "f1_percentiles": {str(p): round(float(np.percentile(f1, p)), 4) for p in (10, 25, 50, 75, 90)},
       "words_median": {"answer": float(np.median([x["words"] for x in items])), "reference": float(np.median([x["ref_words"] for x in items]))},
       "verbatim_train_answer_share": round(float(np.mean([a in train for a in ans.values()])), 4),
       "degenerate_share": round(float(np.mean([degenerate(a) for a in ans.values()])), 4),
       "reference_words": by(length), "overlap": by(lambda x: x["overlap"]), "region": by(lambda x: x["region"]),
       "none_semantic": by(lambda x: f"none, {sem[x['id']]}" if x["overlap"] == "none" else "other"), "category": by(lambda x: x["category"])}
(ROOT / "results/phase2b/error_slices_dev.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
