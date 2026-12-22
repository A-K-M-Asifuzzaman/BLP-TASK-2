"""Run: .venv/bin/python -m pytest -q tests      (needs scripts/prepare_data.py to have run)"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluate as ev  # noqa: E402
import lm  # noqa: E402

DEV = [json.loads(l) for l in open(ROOT / "data/dev.jsonl")]


def test_data_matches_manifest():
    subprocess.run([sys.executable, ROOT / "scripts/prepare_data.py"], check=True)


def test_splits_disjoint_by_id():
    ids = [{json.loads(l)["id"] for l in open(ROOT / f"data/{s}.jsonl")} for s in ("train", "dev", "dev_test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_prompt_never_contains_answer_and_loss_covers_answer_only():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(lm.MODEL, revision=lm.REVISION)
    for r in DEV[:200]:
        blind = {k: v for k, v in r.items() if k != "answer"}
        for style in ("plain", "region"):
            assert lm.prompt_for(blind, style) == lm.prompt_for(r, style)
            ids, lab = lm.encode(tok, r, style, 4096)
            k = sum(x == -100 for x in lab)
            assert ids[:k] == tok(lm.prompt_for(blind, style))["input_ids"]
            assert lab[k:] == ids[k:] and lab[-1] == tok.eos_token_id
            assert tok.decode(lab[k:-1], clean_up_tokenization_spaces=False).strip() == r["answer"].strip()


@pytest.fixture(scope="module")
def controlled():
    s = DEV[:32]
    return [r["question"] for r in s], [r["answer"] for r in s]


def test_official_scorer_regression(controlled):
    """frozen numbers: any change in encoder, layer, normaliser or library shows up here"""
    q, a = controlled
    want = json.loads((ROOT / "configs/scorer_regression.json").read_text())
    mean = lambda x: sum(x) / len(x)  # noqa: E731
    assert mean(ev.bertscore(a, a, "cpu")[2]) == pytest.approx(1.0, abs=1e-5)
    P, R, F = ev.bertscore(q, a, "cpu")
    assert [mean(P), mean(R), mean(F)] == pytest.approx(want["question_as_answer_PRF"], abs=1e-4)
    P, R, F = ev.bertscore(a, q, "cpu", batch_size=5)  # swapping roles swaps P and R; batch size is irrelevant
    assert [mean(R), mean(P), mean(F)] == pytest.approx(want["question_as_answer_PRF"], abs=1e-4)
    assert ev.bertscore([""], ["ঢাকা"], "cpu")[2] == [0.0]


def test_submission_roundtrip_and_checker_rejects_bad_files(tmp_path):
    gold = ROOT / "data/dev.jsonl"
    good = tmp_path / "task.jsonl"
    lm.write_task(good, DEV, {r["id"]: "ঢাকা" for r in DEV}, "m")
    assert ev.check_format(str(good), test_file=str(gold))
    lines = good.read_text().splitlines()
    for bad in (lines[1:], lines + lines[:1], [lines[0].replace('"bn"', '"hi"')] + lines[1:], ["{bad"] + lines[1:]):
        good.write_text("\n".join(bad) + "\n")
        assert not ev.check_format(str(good), test_file=str(gold))


def test_script_check():
    assert ev.script_ok("ঢাকা বাংলাদেশের রাজধানী", "bn") and not ev.script_ok("Dhaka is the capital", "bn")


def test_make_submission_rejects_incomplete(tmp_path):
    good = tmp_path / "p.jsonl"
    lm.write_task(good, DEV, {r["id"]: "ঢাকা" for r in DEV}, "m")
    run = lambda pred: subprocess.run([sys.executable, ROOT / "scripts/make_submission.py", "--pred", pred,  # noqa: E731
                                       "--questions", ROOT / "data/dev.jsonl", "--out", tmp_path / "o"], capture_output=True)
    assert run(good).returncode == 0 and (tmp_path / "o/task.zip").exists()
    bad = tmp_path / "bad.jsonl"
    bad.write_text("".join(good.read_text().splitlines(keepends=True)[1:]))
    assert run(bad).returncode != 0


def test_no_repeat_in_answer_ignores_prompt():
    import torch
    proc = lm.NoRepeatInAnswer(3, prompt_len=3)
    ids = torch.tensor([[5, 6, 7, 5, 6, 9, 5, 6]])  # prompt 5 6 7 | answer 5 6 9 5 6
    s = proc(ids, torch.zeros(1, 12))
    assert s[0, 9] == -float("inf") and s[0, 7] == 0  # "5 6 9" seen in the answer; "5 6 7" only in the prompt
    assert (proc(torch.tensor([[5, 6, 7, 5, 6]]), torch.zeros(1, 12)) == 0).all()  # "5 6" never continued in the answer


def test_rag_train_contexts_are_leakage_safe():
    """built by scripts/build_rag.py: no self, no same normalised question, no target answer in any train context"""
    sys.path.insert(0, str(ROOT / "scripts"))
    from audit_data import norm
    rows = [json.loads(l) for l in open(ROOT / "data/rag/train.jsonl", encoding="utf-8")]
    by_id = {r["id"]: r for r in rows}
    for r in rows:
        assert r["id"] not in r["ctx_ids"] and len(r["ctx"]) == 3
        for cid in r["ctx_ids"]:
            c = by_id[cid]
            assert norm(c["question"]) != norm(r["question"])
            assert norm(c["answer"]) != norm(r["answer"])
        blind = {k: v for k, v in r.items() if k != "answer"}
        assert lm.prompt_for(blind, "rag3") == lm.prompt_for(r, "rag3")
    dev_ids = {json.loads(l)["id"] for l in open(ROOT / "data/dev.jsonl")} | {json.loads(l)["id"] for l in open(ROOT / "data/dev_test.jsonl")}
    for s in ("dev", "dev_test"):  # dev / dev-test contexts come from train only
        for l in open(ROOT / f"data/rag/{s}.jsonl", encoding="utf-8"):
            assert all(c in by_id and c not in dev_ids for c in json.loads(l)["ctx_ids"])
