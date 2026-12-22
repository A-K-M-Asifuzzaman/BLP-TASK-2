"""Inference only, on the Mac GPU (MPS): base model + LoRA adapter, merged, fp16. Same lm.generate as on Kaggle.

    python scripts/local_generate.py --adapter checkpoints/m01_epoch1 --split dev --out results/dev/m01_mps.jsonl [--no-repeat 4]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import lm  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--adapter", required=True)
p.add_argument("--split", required=True, help="dev | dev_test | rag/dev | rag/dev_shuf ...")
p.add_argument("--style", default="plain", help="plain | ragK")
p.add_argument("--out", required=True)
p.add_argument("--no-repeat", type=int, default=0, help="HF no_repeat_ngram_size (also counts the prompt)")
p.add_argument("--answer-no-repeat", type=int, default=0, help="n-gram ban inside the generated answer only")
p.add_argument("--bs", type=int, default=48)
p.add_argument("--name", default="titulm-3b-lora-2A-bn")
p.add_argument("--sample", type=int, default=0, help="random subset (seed 0) for the Mac-vs-T4 parity check")
a = p.parse_args()
lm.DEV = "mps"
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(lm.MODEL, revision=lm.REVISION)
tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(lm.MODEL, revision=lm.REVISION, dtype=torch.float16).to("mps")
m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload().eval()
rows = lm.read(ROOT / f"data/{a.split}.jsonl")
if a.sample:
    import random
    rows = random.Random(0).sample(rows, a.sample)
def write_partial(path, rows, ans, name):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": r["id"], "answer": ans[r["id"]]}, ensure_ascii=False) + "\n" for r in rows)


kw = {"do_sample": False, **({"no_repeat_ngram_size": a.no_repeat} if a.no_repeat else {})}
t = time.time()
g = lm.generate(m, tok, rows, style=a.style, bs=a.bs, max_new=160, answer_no_repeat=a.answer_no_repeat, **kw)  # 160 = the Kaggle M01 setting
(lm.write_task if not a.sample else write_partial)(a.out, rows, {k: v[0] for k, v in g.items()}, a.name)
json.dump({"adapter": a.adapter, "split": a.split, "device": "mps", "style": a.style, "decoding": {**kw, "answer_no_repeat": a.answer_no_repeat}, "max_new_tokens": 160, "bs": a.bs,
           "seconds": round(time.time() - t), "torch": torch.__version__},
          open(a.out.replace(".jsonl", ".meta.json"), "w"), indent=1)
print("done", a.out, round(time.time() - t), "s")
