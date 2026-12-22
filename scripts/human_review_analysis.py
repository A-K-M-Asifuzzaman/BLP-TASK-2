"""Analyse HUMAN review labels: validation, unblinding, per-system results, inter-rater agreement.

    python scripts/human_review_analysis.py results/phase2b/review [--split dev]
Reads <dir>/human/reviewer1.csv (required) and reviewer2.csv (optional), plus <dir>/key.json.
Human labels are never mixed with LLM labels. If <dir>/labels_claude_PROVISIONAL.csv exists, its agreement WITH the
human labels is reported separately, as a check on the LLM labels, not as evidence.
Writes <dir>/human/analysis.json (aggregates only).
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"factual": {"correct", "partial", "incorrect", "unverifiable"}, "misleading": {"yes", "no"},
           "region_mismatch": {"yes", "no", "na"}, "cultural": {"appropriate", "inappropriate", "na"},
           "fluency": {"1", "2", "3"}, "completeness": {"complete", "partial", "missing"},
           "copied_wrong_answer": {"yes", "no", "unsure"}}
SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "unverifiable": 0.0, "unsupported": 0.0}


def read(path):
    rows = {}
    for n, r in enumerate(csv.DictReader(open(path, encoding="utf-8-sig")), 2):
        for c, ok in ALLOWED.items():
            v = r[c].strip().lower()
            if v not in ok:
                raise SystemExit(f"{path.name} line {n}: {c}={r[c]!r} not in {sorted(ok)}")
            r[c] = v
        rows[(r["item"], r["slot"])] = r
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir"), p.add_argument("--split", default="dev")
    a = p.parse_args()
    d = Path(a.dir)
    key = json.load(open(d / "key.json"))
    flags = json.load(open(ROOT / f"data/flags_{a.split}.json"))
    W = {c: n / len(flags) for c, n in Counter(flags.values()).items()}
    r1 = read(d / "human/reviewer1.csv")
    assert len(r1) == sum(len(v["slots"]) for v in key.values()), "reviewer1 must label every answer"
    sys_of = {(i, str(j + 1)): s for i, v in key.items() for j, s in enumerate(v["slots"])}
    out = {"source": "HUMAN", "weights": W, "systems": {}, "agreement": {}}
    rng = np.random.default_rng(0)
    for s in sorted({x for v in key.values() for x in v["slots"]}):
        rows = {k: r for k, r in r1.items() if sys_of[k] == s}
        per = {c: np.array([SCORE[r["factual"]] for k, r in rows.items() if key[k[0]]["class"] == c]) for c in W}
        boot = sum(W[c] * per[c][rng.integers(0, len(per[c]), (10000, len(per[c])))].mean(1) for c in W if len(per[c]))
        out["systems"][s] = {
            "factual": dict(Counter(r["factual"] for r in rows.values())),
            "score_population_weighted": round(float(sum(W[c] * per[c].mean() for c in W if len(per[c]))), 3),
            "ci95": [round(float(x), 3) for x in np.percentile(boot, [2.5, 97.5])],
            **{f"score_{c}": round(float(per[c].mean()), 3) for c in W if len(per[c])},
            **{f"{f}_yes": sum(r[f] == "yes" for r in rows.values()) for f in ("misleading", "region_mismatch", "copied_wrong_answer")},
            "cultural_inappropriate": sum(r["cultural"] == "inappropriate" for r in rows.values()),
            "fluency_mean": round(float(np.mean([int(r["fluency"]) for r in rows.values()])), 2),
            "completeness": dict(Counter(r["completeness"] for r in rows.values()))}
    f2 = d / "human/reviewer2.csv"
    if f2.exists():
        r2 = read(f2)
        shared = sorted(set(r1) & set(r2))
        ordinal = {"incorrect": 0, "unverifiable": 0, "partial": 1, "correct": 2}
        for field in ("factual", "misleading", "region_mismatch", "cultural", "fluency"):
            x, y = [r1[k][field] for k in shared], [r2[k][field] for k in shared]
            out["agreement"][field] = {"n": len(shared), "percent": round(float(np.mean([u == v for u, v in zip(x, y)])), 3),
                                       "cohen_kappa": round(float(cohen_kappa_score(x, y)), 3)}
        x = [ordinal[r1[k]["factual"]] for k in shared]
        y = [ordinal[r2[k]["factual"]] for k in shared]
        out["agreement"]["factual_ordinal_linear_weighted_kappa"] = round(float(cohen_kappa_score(x, y, weights="linear")), 3)
    llm = d / "labels_claude_PROVISIONAL.csv"
    if llm.exists():
        L = {(r["item"], r["slot"]): r["factual"].replace("unsupported", "unverifiable") for r in csv.DictReader(open(llm))}
        ks = sorted(set(L) & set(r1))
        out["llm_vs_human_check"] = {"n": len(ks), "percent": round(float(np.mean([L[k] == r1[k]["factual"] for k in ks])), 3),
                                     "cohen_kappa": round(float(cohen_kappa_score([L[k] for k in ks], [r1[k]["factual"] for k in ks])), 3),
                                     "note": "LLM labels are not human labels; this only measures how far to trust them"}
    o = d / "human/analysis.json"
    o.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
