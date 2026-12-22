"""Phase 2C checks. Run: .venv/bin/python -m pytest -q tests/test_phase2c.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))


def test_holm_and_bootstrap_p():
    from p2c_report import boot, holm
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "b": 0.06, "c": 0.06}
    r = boot(np.full(50, 0.1) + np.random.default_rng(1).normal(0, 0.01, 50), np.random.default_rng(0))
    assert r["p"] == 0 and r["ci95"][0] > 0
    assert boot(np.random.default_rng(2).normal(0, 1, 200), np.random.default_rng(0))["p"] > 0.05


@pytest.mark.skipif(not (ROOT / "data/rag2c/dense/dev.jsonl").exists(), reason="dense contexts not built (scripts/build_rag2c.py needs the e5 encoder)")
def test_rag2c_contexts_are_train_only_question_ranked_and_reproduce_c():
    tr = {json.loads(l)["id"] for l in open(ROOT / "data/train.jsonl")}
    man = json.load(open(ROOT / "results/phase2c/retrieval/manifest.json"))
    import hashlib
    import lm
    old = [json.loads(l) for l in open(ROOT / "data/rag/dev.jsonl", encoding="utf-8")]
    for m in ("tfidf", "dense", "hybrid"):
        p = ROOT / f"data/rag2c/{m}/dev.jsonl"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == man["files"][f"{m}/dev.jsonl"]
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        assert all(set(r["ctx_ids"]) <= tr and r["id"] not in r["ctx_ids"] for r in rows)
        if m == "tfidf":
            assert all(lm.prompt_for(a, "rag2") == lm.prompt_for(b, "rag2") for a, b in zip(old, rows))
        # the ranking cannot depend on the reference: blanking it must not change the prompt
        assert all(lm.prompt_for({**r, "answer": ""}, "rag4") == lm.prompt_for(r, "rag4") for r in rows[:50])


def test_kaggle_env_isolates_secondary(tmp_path, monkeypatch):
    import kaggle_account as ka
    reg = tmp_path / "reg"
    (reg / "secondary").mkdir(parents=True)
    (reg / "accounts.json").write_text('{"primary": {"username": "p"}, "secondary": {"username": "s"}}')
    monkeypatch.setattr(ka, "REG", reg)
    monkeypatch.setenv("KAGGLE_KEY", "x")
    e = ka.env("secondary")
    assert e["HOME"] == str(reg / "secondary") and "KAGGLE_KEY" not in e
    assert "KAGGLE_KEY" not in ka.env("primary")
    (reg / "secondary/.kaggle").mkdir()
    try:
        ka.env("secondary")
        raise AssertionError("shadowing .kaggle not refused")
    except SystemExit:
        pass
