"""Build and check an official 2A-bn task.jsonl (and task.zip) from a predictions file.

    python scripts/make_submission.py --pred results/dev_test/m01.jsonl --questions data/dev_test.jsonl --out submissions/devtest_m01
The questions file only needs id/lang/question; reference answers are never read here.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/blp27_task2"))
from format_checker.task import check_format  # noqa: E402
from scorer.task import script_ok  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--pred", required=True)
p.add_argument("--questions", required=True)
p.add_argument("--out", required=True)
p.add_argument("--model", default=None, help="override the model name (one name per 2A language)")
a = p.parse_args()

qs = [{"id": r["id"], "lang": r["lang"]} for r in map(json.loads, open(a.questions, encoding="utf-8"))]
pred = {}
for r in map(json.loads, open(a.pred, encoding="utf-8")):
    assert r["id"] not in pred, f"duplicate id {r['id']}"
    pred[r["id"]] = r
bn = [q for q in qs if q["lang"] == "bn"]
missing = [q["id"] for q in bn if q["id"] not in pred]
extra = set(pred) - {q["id"] for q in bn}
assert not missing and not extra, f"missing {len(missing)}, extra {len(extra)}"
models = {a.model or pred[q["id"]]["model"] for q in bn}
assert len(models) == 1, f"2A needs one model name, got {models}"
model = models.pop()
rows = [{"id": q["id"], "subtask": "2A", "lang": "bn", "answer": pred[q["id"]]["answer"].strip(), "model": model}
        for q in bn]
report = {"rows": len(rows), "empty": sum(not r["answer"] for r in rows),
          "not_bangla_script": sum(bool(r["answer"]) and not script_ok(r["answer"], "bn") for r in rows)}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
task = out / "task.jsonl"
with open(task, "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
ok = check_format(str(task), test_file=a.questions)
report["official_format_checker"] = "PASSED" if ok else "FAILED"
with zipfile.ZipFile(out / "task.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(task, "task.jsonl")
(out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
print(report)
sys.exit(0 if ok and not report["empty"] else 1)
