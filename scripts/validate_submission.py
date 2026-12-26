"""Validate a finished submission (task.jsonl or task.zip) before any upload. Light: no model is loaded.

    python scripts/validate_submission.py submissions/devtest_p2b_C/task.zip --questions data/dev_test.jsonl
Checks: a zip holds exactly one .jsonl; the official format checker with --test-file passes; every bn question is
answered exactly once, no answer is empty, one model name. Exit code 0 only if everything passes.
"""
import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/blp27_task2"))
from format_checker.task import check_format  # noqa: E402

a = argparse.ArgumentParser()
a.add_argument("submission"), a.add_argument("--questions", required=True)
a = a.parse_args()
p = Path(a.submission)
if p.suffix == ".zip":
    names = zipfile.ZipFile(p).namelist()
    assert len(names) == 1 and names[0].endswith(".jsonl"), f"zip must hold exactly one .jsonl, has {names}"
    p = Path(zipfile.ZipFile(p).extract(names[0], tempfile.mkdtemp()))
rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
qs = {r["id"] for r in map(json.loads, open(a.questions, encoding="utf-8")) if r["lang"] == "bn"}
ids = [r["id"] for r in rows if r.get("subtask") == "2A" and r.get("lang") == "bn"]
rep = {"rows": len(rows), "bn_2A_rows": len(ids), "duplicates": len(ids) - len(set(ids)), "missing": len(qs - set(ids)),
       "extra": len(set(ids) - qs), "empty_answers": sum(not str(r.get("answer", "")).strip() for r in rows),
       "model_names": sorted({r.get("model") for r in rows}), "official_format_checker": check_format(str(p), test_file=a.questions)}
ok = rep["official_format_checker"] and not (rep["duplicates"] or rep["missing"] or rep["extra"] or rep["empty_answers"]) and len(rep["model_names"]) == 1
print(json.dumps(rep | {"valid": ok}, ensure_ascii=False))
sys.exit(0 if ok else 1)
