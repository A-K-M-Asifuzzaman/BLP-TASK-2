"""Population-weighted factuality estimates for a stratified review (corrects equal 20/20/20 allocation).

    python scripts/review_weighted.py results/phase2b/review/labels_claude_PROVISIONAL.csv --split dev
Strata = Phase 2A overlap classes; weights = their share of the split. Uncertainty: stratified bootstrap (items
resampled within each stratum, 10,000 draws), sampling unit = question. Per-stratum means are reported with the same
bootstrap. Score: correct 1, partial 0.5, otherwise 0. Writes <labels>.weighted.json next to the labels.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "unsupported": 0.0}
p = argparse.ArgumentParser()
p.add_argument("labels"), p.add_argument("--split", default="dev"), p.add_argument("--draws", type=int, default=10000)
a = p.parse_args()
lab = Path(a.labels)
key = json.load(open(lab.parent / "key.json"))
flags = json.load(open(ROOT / f"data/flags_{a.split}.json"))
W = {c: n / len(flags) for c, n in Counter(flags.values()).items()}
score = {}  # system -> item -> score
for r in csv.DictReader(open(lab)):
    k = key[r["item"]]
    score.setdefault(k["slots"][int(r["slot"]) - 1], {})[r["item"]] = S[r["factual"]]
strata = {c: sorted((i for i in key if key[i]["class"] == c), key=int) for c in W}
rng = np.random.default_rng(0)
draws = {c: rng.integers(0, len(v), (a.draws, len(v))) for c, v in strata.items()}


def est(vals):  # vals: stratum -> np.array over items (same item order for every system)
    point = sum(W[c] * vals[c].mean() for c in W)
    boot = sum(W[c] * vals[c][draws[c]].mean(1) for c in W)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"estimate": round(float(point), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}


out = {"labels": lab.name, "provisional": "PROVISIONAL" in lab.name, "weights": {c: round(w, 4) for c, w in W.items()},
       "n_per_stratum": {c: len(v) for c, v in strata.items()}, "systems": {}, "differences": {}}
V = {s: {c: np.array([score[s][i] for i in strata[c]]) for c in W} for s in score}
for s in sorted(V):
    out["systems"][s] = {"population_weighted": est(V[s]), "unweighted_sample_mean": round(float(np.mean(list(score[s].values()))), 3)}
    for c in W:  # per-stratum mean with within-stratum bootstrap
        b = V[s][c][draws[c]].mean(1)
        out["systems"][s][f"stratum_{c}"] = {"mean": round(float(V[s][c].mean()), 3),
                                             "ci95": [round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])]}
names = sorted(V)
for i, x in enumerate(names):
    for y in names[i + 1:]:
        out["differences"][f"{x}-{y}"] = est({c: V[x][c] - V[y][c] for c in W})
o = lab.with_suffix(".weighted.json")
o.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
