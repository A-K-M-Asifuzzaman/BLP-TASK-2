"""CPU smoke test of the Phase 2D Kaggle script with a tiny RANDOM model (not collected by pytest by default).

    .venv/bin/python tests/smoke_p2d.py pilot      # and, independently: tests/smoke_p2d.py predict
Exercises: both workers, every condition (greedy, min-length, beam), resumable shards, merge, the E0 control,
official scoring, and the predict mode with the official format checker. Outputs are meaningless by design.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def tiny(d):
    import lm
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    tok = AutoTokenizer.from_pretrained(lm.MODEL, revision=lm.REVISION)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048, eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id)
    m = LlamaForCausalLM(cfg)
    m.save_pretrained(d / "tiny"), tok.save_pretrained(d / "tiny")
    get_peft_model(m, LoraConfig(r=2, target_modules=["q_proj", "v_proj"])).save_pretrained(d / "adapter")


def run(env):
    r = subprocess.run([sys.executable, str(ROOT / "notebooks/kaggle/p2d.py")], env={**os.environ, **env}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def setup():
    d = Path(tempfile.mkdtemp())
    tiny(d)
    return d, {"P2D_TEST": "1", "TINY": str(d / "tiny"), "ADAPTER": str(d / "adapter"), "OUT": str(d / "out"), "PROJ": str(ROOT)}


def pilot():
    d, base = setup()
    run({**base, "MODE": "pilot"})
    o = d / "out/p2d_pilot"
    meta = json.loads((o / "meta.json").read_text())
    assert all(meta["complete"].values()) and set(meta["complete"]) == {"C0", "M24", "M46", "B4", "B4L2"}, meta["complete"]
    for c in ("C0", "M24", "M46", "B4", "B4L2", "E0"):
        assert len((o / f"{c}.items.jsonl").read_text().splitlines()) == 8, c
    assert not (o / "gold.jsonl").exists() and not (o / "rows.jsonl").exists(), "reference text left in the output"
    m24 = [json.loads(l)["answer_tokens"] for l in open(o / "M24.tokens.jsonl")]
    print("pilot ok; M24 answer tokens:", m24)


def predict():
    d, base = setup()
    q = d / "questions.jsonl"  # a blind question file, like the hidden test set
    rows = [json.loads(l) for l in open(ROOT / "data/dev.jsonl", encoding="utf-8")][:6]
    q.write_text("".join(json.dumps({"id": r["id"], "lang": r["lang"], "question": r["question"]}, ensure_ascii=False) + "\n" for r in rows))
    run({**base, "MODE": "predict", "INPUT": str(q), "COND": "B4L2", "SPLIT": "smoke"})
    rep = json.loads((d / "out/p2d_predict_smoke/submission/report.json").read_text())
    assert rep["official_format_checker"] == "PASSED" and rep["rows"] == 6, rep
    print("predict ok:", rep)


if __name__ == "__main__":
    {"pilot": pilot, "predict": predict}[sys.argv[1]]()
