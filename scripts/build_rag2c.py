"""Phase 2C dev contexts: char TF-IDF, one pinned dense encoder, and their reciprocal-rank fusion. Train pool only.

    python scripts/build_rag2c.py --encoder e5-base --field qa
Queries use the dev QUESTION only; dev references are never read here. Writes, per method in {tfidf, dense, hybrid}:
  data/rag2c/<method>/dev.jsonl        rows + ctx (top 8, most similar first) + ctx_ids        (gitignored: text)
  data/rag2c/<method>/dev_shuf.jsonl   each row gets another dev row's context (same derangement as Phase 2B)
  data/rag2c/<method>/dev_mix4.jsonl   top-2 relevant + 2 from the shuffled context (length-matched control for K=4)
  results/phase2c/retrieval/<method>_dev_ranking.json   ids and scores of the top 8 per dev question (no text)
and results/phase2c/retrieval/manifest.json with encoder revision, settings and SHA-256 of every file.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audit_data import ROOT, load, norm  # noqa: E402
from build_rag import tfidf, top  # noqa: E402
from dense_index import ENCODERS, encode, passages, topk  # noqa: E402

N, RRF_K, POOL = 8, 60, 50


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=sorted(ENCODERS)), ap.add_argument("--field", required=True, choices=["q", "qa"])
    a = ap.parse_args()
    tr, dev = load("train"), load("dev")
    blind = [{k: v for k, v in r.items() if k != "answer"} for r in dev]  # nothing below can see a dev reference
    qv, Tq = tfidf([norm(r["question"]) for r in tr])
    li, ls = top(qv.transform([norm(r["question"]) for r in blind]), Tq, POOL)
    P = encode(a.encoder, passages(tr, a.field), "passage")
    Q = encode(a.encoder, [r["question"].strip() for r in blind], "query")
    di, ds = topk(Q, P, POOL)
    hy_i, hy_s = [], []
    for r in range(len(blind)):
        sc = {}
        for rank, j in enumerate(li[r]):
            sc[j] = sc.get(j, 0) + 1 / (RRF_K + rank + 1)
        for rank, j in enumerate(di[r]):
            sc[j] = sc.get(j, 0) + 1 / (RRF_K + rank + 1)
        best = sorted(sc, key=lambda j: (-sc[j], j))[:N]
        hy_i.append(best), hy_s.append([sc[j] for j in best])
    methods = {"tfidf": (li[:, :N], ls[:, :N]), "dense": (di[:, :N], ds[:, :N]), "hybrid": (np.array(hy_i), np.array(hy_s))}
    # C must be reproduced exactly: TF-IDF top-2 here == Phase 2B contexts
    old = [json.loads(l)["ctx_ids"][:2] for l in open(ROOT / "data/rag/dev.jsonl", encoding="utf-8")]
    assert all([tr[j]["id"] for j in li[r, :2]] == old[r] for r in range(len(dev))), "TF-IDF top-2 differs from Phase 2B"
    rng = np.random.default_rng(20261222)  # Phase 2B derangement
    order = rng.permutation(len(dev))
    perm = np.empty_like(order)
    perm[order] = np.roll(order, -1)
    man = {"train_pool": len(tr), "top_n": N, "rrf_k": RRF_K, "fusion_pool": POOL, "encoder": a.encoder,
           "encoder_id": ENCODERS[a.encoder][0], "encoder_revision": ENCODERS[a.encoder][1], "pooling": ENCODERS[a.encoder][2],
           "field": a.field, "query": "dev question only", "files": {}}
    out_r = ROOT / "results/phase2c/retrieval"
    out_r.mkdir(parents=True, exist_ok=True)
    for m, (I, S) in methods.items():
        d = ROOT / "data/rag2c" / m
        d.mkdir(parents=True, exist_ok=True)
        ctx = [[[tr[j]["question"], tr[j]["answer"], round(float(s), 4)] for j, s in zip(I[r], S[r])] for r in range(len(dev))]
        ids = [[tr[j]["id"] for j in I[r]] for r in range(len(dev))]
        for name, c_of in (("dev", lambda r: (ctx[r], ids[r])), ("dev_shuf", lambda r: (ctx[perm[r]], ids[perm[r]])),
                           ("dev_mix4", lambda r: (ctx[r][:2] + ctx[perm[r]][:2], ids[r][:2] + ids[perm[r]][:2]))):
            with open(d / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for r, row in enumerate(dev):  # the full row is written (scorer needs nothing from here; answer kept for analysis)
                    c, i = c_of(r)
                    f.write(json.dumps({**row, "ctx": c, "ctx_ids": i}, ensure_ascii=False) + "\n")
            man["files"][f"{m}/{name}.jsonl"] = sha(d / f"{name}.jsonl")
        rk = out_r / f"{m}_dev_ranking.json"
        rk.write_text(json.dumps({dev[r]["id"]: [[i, round(float(s), 4)] for i, s in zip(ids[r], S[r])] for r in range(len(dev))}))
        man["files"][rk.name] = sha(rk)
    (out_r / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
