# The 60-item factuality sample (M01, development split)

`m01.review_claude_labels.csv` holds the item ids, region, category, and the labels and error notes. The labels were made by
Claude (a language model), **not by a person**. The questions, references and answers are not included.

## Rebuild the text

Needs the official data (`python scripts/prepare_data.py`). Run in the repository root:

```bash
python src/analyze.py --gold data/dev.jsonl --pred results/dev/m01.jsonl --out /tmp/m01 --review 60
python - <<'PY'
import csv, hashlib
read = lambda f: list(csv.DictReader(open(f, encoding="utf-8", newline="")))
text = {r["id"]: r for r in read("/tmp/m01.review.csv")}
labels = read("results/dev/m01.review_claude_labels.csv")
cols = ["id", "region", "category", "question", "reference", "answer", *list(labels[0])[3:]]
with open("/tmp/m01.review_claude_labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, cols)
    w.writeheader()
    w.writerows({**{c: text[r["id"]][c] for c in cols[3:6]}, **r} for r in labels)
for f in ("/tmp/m01.review.csv", "/tmp/m01.review_claude_labels.csv"):
    print(hashlib.sha256(open(f, "rb").read()).hexdigest(), f)
PY
```

Both files are then identical to the originals:

```
e70d1158579062cc61799d93d824a4b3b04753901ba81b49669bd9beee4a1550  m01.review.csv
12bf01cbf6d1724739993e318a0da074c8826632cb99f32436fa4896ce5d9398  m01.review_claude_labels.csv
```

## Earlier public exposure

From 22 to 26 December 2026 both files were public here with the text of 60 dev questions, their reference answers and M01's answers,
without attribution. The text was removed from the current files because it was not needed. **It is still in the Git history and in older
branches,** which were not rewritten because later work pins commits. GitHub reported 252 clones from 98 sources in the 14 days
before the removal, some of them our own automated runs, so copies elsewhere are possible. The organisers publish the same dev data
themselves; no hidden test data were involved.

## Attribution

Questions and references: MultiNativQA (Hasan et al., 2025), https://huggingface.co/datasets/QCRI/MultiNativQA,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Some stored model predictions under `results/` repeat training
answers from this dataset word for word; the same licence and attribution apply to them.
