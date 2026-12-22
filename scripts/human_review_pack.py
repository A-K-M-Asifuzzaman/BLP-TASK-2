"""Reviewer packages for HUMAN factuality annotation (one row per answer; system identities hidden).

    python scripts/human_review_pack.py results/phase2b/review --shared 30
Reads <dir>/sheet.csv and key.json from build_review.py. Writes into <dir>/human/ (gitignored: dataset text):
  reviewer1.csv   all items, one row per answer, empty label columns   (UTF-8 with BOM so Excel shows Bangla)
  reviewer2.csv   the first --shared items only (the item order is already random), for inter-rater agreement
Label columns and allowed values: docs/phase2c/HUMAN_REVIEW_PROTOCOL.md. The key is never copied into human/.
"""
import argparse
import csv
from pathlib import Path

COLS = ["factual", "misleading", "region_mismatch", "cultural", "fluency", "completeness", "copied_wrong_answer",
        "source_checked", "note"]
p = argparse.ArgumentParser()
p.add_argument("dir"), p.add_argument("--shared", type=int, default=30)
a = p.parse_args()
d = Path(a.dir)
rows = list(csv.DictReader(open(d / "sheet.csv", encoding="utf-8")))
k = sum(c.startswith("answer_") for c in rows[0])
out = d / "human"
out.mkdir(exist_ok=True)
for name, items in (("reviewer1", rows), ("reviewer2", rows[:a.shared])):
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "slot", "question", "reference_may_be_noisy", "answer", *COLS])
        for r in items:
            for j in range(1, k + 1):
                w.writerow([r["item"], j, r["question"], r["reference_may_be_noisy"], r[f"answer_{j}"], *[""] * len(COLS)])
print(out, "reviewer1:", len(rows) * k, "rows; reviewer2:", a.shared * k, "rows")
