"""Paired bootstrap of the BERTScore-F1 difference between two scored systems on the same items.

    python scripts/compare.py results/dev/m01 results/dev/mt5_1ep [--slice overlap=none]
"""
import argparse
import json
import random

p = argparse.ArgumentParser()
p.add_argument("a"), p.add_argument("b")
p.add_argument("--slice", default=None, help="key=value on item fields, e.g. overlap=none or region=bd")
p.add_argument("--n", type=int, default=10000)
a = p.parse_args()
A = {json.loads(l)["id"]: json.loads(l) for l in open(a.a + ".items.jsonl")}
B = {json.loads(l)["id"]: json.loads(l)["f1"] for l in open(a.b + ".items.jsonl")}
ids = [i for i in A if not a.slice or str(A[i].get(a.slice.split("=")[0])) == a.slice.split("=")[1]]
d = [A[i]["f1"] - B[i] for i in ids]
rng = random.Random(0)
boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(a.n))
mean = sum(d) / len(d)
lo, hi = boot[int(0.025 * a.n)], boot[int(0.975 * a.n)]
print(json.dumps({"a": a.a, "b": a.b, "slice": a.slice, "n": len(d), "mean_diff": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
                  "a_wins_share": round(sum(x > 0 for x in d) / len(d), 3), "significant": not lo <= 0 <= hi}))
