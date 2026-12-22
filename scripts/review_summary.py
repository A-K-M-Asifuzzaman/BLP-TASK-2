"""Unblind a labels file of the factuality review and summarise it per system.

    python scripts/review_summary.py results/phase2b/review/labels_claude_PROVISIONAL.csv
Score per answer: correct 1, partial 0.5, incorrect / unsupported 0. Paired item-level bootstrap for system differences.
Writes <labels>.summary.json (aggregates only; no dataset text).
"""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

lab_path = Path(sys.argv[1])
key_path = lab_path.parent / "key.json"
key = json.load(open(key_path))
S = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "unsupported": 0.0}
per = defaultdict(dict)  # system -> item -> row
for r in csv.DictReader(open(lab_path)):
    k = key[r["item"]]
    per[k["slots"][int(r["slot"]) - 1]][r["item"]] = {**r, "class": k["class"]}
systems = sorted(per)
assert all(len(per[s]) == len(key) for s in systems), "every item needs a label for every system"
out = {"labels": str(lab_path.name), "provisional": "PROVISIONAL" in lab_path.name, "items": len(key),
       "key_sha256": hashlib.sha256(key_path.read_bytes()).hexdigest(), "systems": {}, "paired": {}}
for s in systems:
    rows = per[s].values()
    d = {"factual": dict(Counter(r["factual"] for r in rows)),
         "score_mean": round(float(np.mean([S[r["factual"]] for r in rows])), 3),
         "correct_share": round(float(np.mean([r["factual"] == "correct" for r in rows])), 3),
         "cultural_inappropriate": sum(r["cultural"] == "inappropriate" for r in rows),
         "language_mean": round(float(np.mean([int(r["language"]) for r in rows])), 2),
         "language_1_broken": sum(r["language"] == "1" for r in rows)}
    for c in ("exact", "near", "none"):
        cr = [r for r in rows if r["class"] == c]
        d[f"score_{c}"] = round(float(np.mean([S[r["factual"]] for r in cr])), 3)
        d[f"correct_{c}"] = f"{sum(r['factual'] == 'correct' for r in cr)}/{len(cr)}"
    out["systems"][s] = d
rng = np.random.default_rng(0)
items = sorted(key, key=int)
for a in systems:
    for b in systems:
        if a < b:
            for c in ("all", "exact", "near", "none"):
                its = [i for i in items if c == "all" or key[i]["class"] == c]
                x = np.array([S[per[a][i]["factual"]] - S[per[b][i]["factual"]] for i in its])
                m = x[rng.integers(0, len(x), (5000, len(x)))].mean(1)
                lo, hi = np.percentile(m, [2.5, 97.5])
                out["paired"][f"{a}-{b}|{c}"] = {"n": len(x), "diff": round(float(x.mean()), 3),
                                                 "ci95": [round(float(lo), 3), round(float(hi), 3)],
                                                 "a_better": int((x > 0).sum()), "b_better": int((x < 0).sum())}
p = lab_path.with_suffix(".summary.json")
p.write_text(json.dumps(out, indent=1) + "\n")
for s, d in out["systems"].items():
    print(s, d)
for k, v in out["paired"].items():
    if k.endswith("|all") or "|none" in k:
        print(k, v)
