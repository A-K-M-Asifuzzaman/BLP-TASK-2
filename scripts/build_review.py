"""Blind, randomised factuality review set: N dev questions per overlap class, one answer from each system, shuffled.

    python scripts/build_review.py --per-class 20 A=results/dev/m01_ansrep4.jsonl B=results/dev/knn1_train.jsonl D=...

Writes results/phase2b/review/ (gitignored: it holds dataset text):
  sheet.csv   item, question, reference (may be noisy), answer_1..answer_k   <- what the reviewer sees
  key.json    {item: {"id": dev id, "class": overlap class, "slots": [system per answer_j]}}
  labels_template.csv   item, slot, factual, cultural, language, note     <- to fill in (rubric: docs/phase2b/REVIEW_RUBRIC.md)
"""
import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("systems", nargs="+", help="NAME=predictions.jsonl")
p.add_argument("--per-class", type=int, default=20)
p.add_argument("--seed", type=int, default=2027)
p.add_argument("--proportional", type=int, default=0, help="N questions allocated by dev overlap prevalence (overrides --per-class)")
p.add_argument("--exclude-key", action="append", default=[], help="key.json of an earlier sheet: its questions are not reused")
p.add_argument("--out", default="results/phase2b/review")
a = p.parse_args()
sys_pred = {n: {json.loads(l)["id"]: json.loads(l)["answer"] for l in open(ROOT / f)} for n, f in (s.split("=", 1) for s in a.systems)}
dev = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/dev.jsonl", encoding="utf-8")}
flags = json.load(open(ROOT / "data/flags_dev.json"))
rng = random.Random(a.seed)
used = {v["id"] for k in a.exclude_key for v in json.load(open(ROOT / k)).values()}
items = []
for cls in ("exact", "near", "none"):
    ids = sorted(i for i in dev if flags[i] == cls and i not in used)
    n = round(a.proportional * sum(f == cls for f in flags.values()) / len(flags)) if a.proportional else a.per_class
    items += [(i, cls) for i in rng.sample(ids, n)]
rng.shuffle(items)
out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
names, key = list(sys_pred), {}
with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as f, open(out / "labels_template.csv", "w", newline="") as g:
    w, t = csv.writer(f), csv.writer(g)
    w.writerow(["item", "question", "reference_may_be_noisy", *[f"answer_{j + 1}" for j in range(len(names))]])
    t.writerow(["item", "slot", "factual", "cultural", "language", "note"])
    for k, (i, cls) in enumerate(items, 1):
        slots = names[:]
        rng.shuffle(slots)
        key[k] = {"id": i, "class": cls, "slots": slots}
        w.writerow([k, dev[i]["question"], dev[i]["answer"], *[sys_pred[s][i] for s in slots]])
        for j in range(len(slots)):
            t.writerow([k, j + 1, "", "", "", ""])
json.dump(key, open(out / "key.json", "w"), indent=1)
print(out, len(items), "items x", len(names), "systems")
