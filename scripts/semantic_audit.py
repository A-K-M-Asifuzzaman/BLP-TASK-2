"""Phase 2C semantic (dense) audit: what the char-TF-IDF audit could not see. Audit only, never used for ranking.

    python scripts/semantic_audit.py
1. dev vs train paraphrases: max e5 cosine of each dev question to any train question, and of each dev REFERENCE
   answer to any train answer (references read here for auditing only), by overlap class.
2. Phase 2B training contexts: dense answer similarity between each train row and the contexts it was trained with
   (the TF-IDF filter dropped answer cosine >= 0.8; how many semantic near-copies stayed?).
3. Phase 2C dev contexts: retrieval agreement and prompt length (tokens, generator tokenizer) per method and K.
Writes results/phase2c/semantic_audit.json and data/flags_semtwin_dev.json (reference has a train-answer twin, cos >= 0.95).
"""
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audit_data import ROOT, load  # noqa: E402
from dense_index import encode  # noqa: E402

TH = (0.85, 0.9, 0.95)


def frac(x, cls):
    out = {}
    for c in sorted(set(cls)):
        v = np.array([a for a, k in zip(x, cls) if k == c])
        out[c] = {"n": len(v), "median": round(float(np.median(v)), 3), **{f">={t}": round(float((v >= t).mean()), 3) for t in TH}}
    return out


def main():
    tr, dev = load("train"), load("dev")
    flags = json.load(open(ROOT / "data/flags_dev.json"))
    cls = [flags[r["id"]] for r in dev]
    E = lambda rows, f, kind: encode("e5-base", [r[f].strip() for r in rows], kind)  # noqa: E731
    Tq, Ta = E(tr, "question", "passage"), E(tr, "answer", "passage")
    Dq, Da = E(dev, "question", "passage"), E(dev, "answer", "passage")  # symmetric passage-passage for paraphrase
    q_max = (Dq @ Tq.T).max(1)
    S = Da @ Ta.T
    a_max = S.max(1)
    out = {"encoder": "intfloat/multilingual-e5-base@d128750", "dev_question_max_cos": frac(q_max, cls),
           "dev_reference_max_cos_to_train_answer": frac(a_max, cls)}
    rng = np.random.default_rng(0)  # calibration: e5 cosines are anisotropic, so compare to random pairs
    i, j = rng.integers(0, len(tr), 20000), rng.integers(0, len(tr), 20000)
    out["random_train_pair_cos"] = {f: {"median": round(float(np.median((M[i] * M[j]).sum(1))), 3),
                                        "p99": round(float(np.percentile((M[i] * M[j]).sum(1), 99)), 3)}
                                    for f, M in (("question", Tq), ("answer", Ta))}
    json.dump({r["id"]: ("twin" if x >= 0.95 else "clean") for r, x in zip(dev, a_max)}, open(ROOT / "data/flags_semtwin_dev.json", "w"))
    none_hi = [r["id"] for r, x, c in zip(dev, a_max, cls) if c == "none" and x >= 0.95]
    out["none_rows_with_semantic_answer_twin_ge_0.95"] = len(none_hi)

    # 2. Phase 2B train contexts
    c = json.loads(gzip.decompress((ROOT / "configs/rag_train_ctx.json.gz").read_bytes()))
    sims = np.array([float(Ta[i] @ Ta[j]) for i, ctx in enumerate(c["idx"]) for j in ctx[:2]])
    out["phase2b_train_ctx_answer_cos"] = {"pairs": len(sims), "median": round(float(np.median(sims)), 3),
                                          **{f">={t}": round(float((sims >= t).mean()), 4) for t in TH}}

    # 3. Phase 2C dev contexts
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("hishab/titulm-llama-3.2-3b-v2.0", revision="ce14af760eff9f6eeed2c44d35266e2e038b688a")
    sys.path.insert(0, str(ROOT))
    from src.lm import prompt_for as build_prompt
    R = {m: [json.loads(l) for l in open(ROOT / f"data/rag2c/{m}/dev.jsonl", encoding="utf-8")] for m in ("tfidf", "dense", "hybrid")}
    agree = defaultdict(dict)
    for k in (2, 4):
        for a, b in (("tfidf", "dense"), ("tfidf", "hybrid"), ("dense", "hybrid")):
            agree[f"K{k}"][f"{a}-{b}"] = round(float(np.mean([len(set(x["ctx_ids"][:k]) & set(y["ctx_ids"][:k])) / k
                                                              for x, y in zip(R[a], R[b])])), 3)
    out["topk_id_overlap"] = agree
    lens = {}
    for m in R:
        for k in (2, 4):
            n = [len(tok(build_prompt(r, f"rag{k}")).input_ids) for r in R[m]]
            lens[f"{m}-K{k}"] = {"mean": round(float(np.mean(n)), 1), "p95": int(np.percentile(n, 95))}
    lens["plain"] = {"mean": round(float(np.mean([len(tok(build_prompt(r, "plain")).input_ids) for r in dev])), 1)}
    out["prompt_tokens"] = lens
    p = ROOT / "results/phase2c/semantic_audit.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
