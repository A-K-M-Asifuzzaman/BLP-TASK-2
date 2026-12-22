"""Phase 2B comparison: per-slice BERTScore F1 and paired bootstrap for the pre-registered pairs.

    python scripts/p2b_report.py dev A=results/dev/m01_ansrep4 B=results/dev/knn1_train C=results/phase2b/dev/C ...
Each NAME=prefix needs prefix.json and prefix.items.jsonl (from src/evaluate.py). Writes results/phase2b/report_<split>.json.
Slices: overlap class (pre-registered) and overlap composition (exploratory; data/flags_comp_<split>.json).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [("D", "A"), ("D", "C"), ("D", "F"), ("D", "E"), ("D", "B"), ("C", "A"), ("C", "B"), ("C", "C-shuf"), ("E", "A"), ("F", "E"), ("C-shuf", "A")]
split, systems = sys.argv[1], dict(s.split("=", 1) for s in sys.argv[2:])
f1 = {n: {json.loads(l)["id"]: json.loads(l)["f1"] for l in open(ROOT / f"{p}.items.jsonl")} for n, p in systems.items()}
ids = sorted(next(iter(f1.values())))
assert all(set(v) == set(ids) for v in f1.values()), "systems must be scored on the same items"
ov = json.load(open(ROOT / f"data/flags_{split}.json"))
comp = json.load(open(ROOT / f"data/flags_comp_{split}.json"))
slices = {"all": ids, **{f"overlap={c}": [i for i in ids if ov[i] == c] for c in ("exact", "near", "none")},
          **{f"comp={c}": [i for i in ids if comp[i] == c] for c in sorted(set(comp.values()))}}
cr = ROOT / f"data/flags_ctxref_{split}.json"  # does the retrieved context contain a near-identical reference? (analysis)
if cr.exists():
    cr = json.load(open(cr))
    slices |= {f"ctx={c}": [i for i in ids if cr[i] == c] for c in ("has_ref", "lacks_ref")}
rng = np.random.default_rng(0)


def boot(d, n=2000):
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"n": len(d), "diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "significant": bool(lo > 0 or hi < 0)}


rep = {"split": split, "systems": systems,
       "overall": {n: {k: v for k, v in json.load(open(ROOT / f"{p}.json"))["overall"].items()} for n, p in systems.items()},
       "slice_f1": {s: {n: round(float(np.mean([f1[n][i] for i in v])), 4) for n in systems} | {"n": len(v)} for s, v in slices.items()},
       "pairs": {}}
for a, b in PAIRS:
    if a in f1 and b in f1:
        rep["pairs"][f"{a}-{b}"] = {s: boot(np.array([f1[a][i] - f1[b][i] for i in v])) for s, v in slices.items() if len(v) >= 10}
out = ROOT / f"results/phase2b/report_{split}.json"
out.write_text(json.dumps(rep, indent=1) + "\n")
print("slice F1:")
for s, v in rep["slice_f1"].items():
    print(f"  {s:32s}", v)
print("pairs (all / exact / near / none):")
for k, v in rep["pairs"].items():
    print(f"  {k:10s}", *[f"{s.split('=')[-1]}: {v[s]['diff']:+.4f} {v[s]['ci95']}{'*' if v[s]['significant'] else ''}"
                         for s in ("all", "overlap=exact", "overlap=near", "overlap=none", "ctx=lacks_ref") if s in v])
