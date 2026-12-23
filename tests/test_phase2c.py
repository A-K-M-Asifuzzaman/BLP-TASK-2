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


def test_kaggle_tools_stop_on_any_account_but_the_allowed_one(monkeypatch):
    import datetime as dt
    from types import SimpleNamespace as R

    import kaggle_account as ka
    monkeypatch.setenv("KAGGLE_KEY", "x")
    assert "KAGGLE_KEY" not in ka.env()
    monkeypatch.setattr(ka, "ACCOUNT", "allowed")
    calls, seen = [], {}
    monkeypatch.setattr(ka, "cli", lambda a: calls.append(a) or R(stdout=seen["view"] if a[0] == "config" else "done", stderr="", returncode=0))
    for view in ("- username: someone-else", "- username: None", "Authentication required"):
        seen["view"] = view
        with pytest.raises(SystemExit):
            ka.run(["kernels", "push"])
    assert ["kernels", "push"] not in calls  # stopped before the call itself
    seen["view"] = "- username: allowed"
    assert ka.run(["kernels", "push"]) == "done"
    monkeypatch.setattr(ka, "ACCOUNT", None)  # no local account file: stop, never fall back
    for seen["view"] in ("- username: allowed", "- username: None", "Authentication required"):
        with pytest.raises(SystemExit):
            ka.verify()
    late = dt.datetime(2026, 12, 26, 1, tzinfo=dt.timezone.utc)
    monkeypatch.setattr(ka, "POLICY_CLEARED", False)
    with pytest.raises(SystemExit, match="policy"):
        ka.check_start(late)
    monkeypatch.setattr(ka, "POLICY_CLEARED", True)
    with pytest.raises(SystemExit, match="before"):
        ka.check_start(dt.datetime(2026, 12, 25, 23, tzinfo=dt.timezone.utc))
    ka.check_start(late)
