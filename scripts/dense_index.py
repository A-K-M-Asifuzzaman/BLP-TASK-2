"""Dense retrieval for Phase 2C: pinned multilingual encoders, cached embeddings, train-only diagnostics.

    python scripts/dense_index.py diagnose        # train-only retriever comparison -> results/phase2c/retriever_diagnostics.json
Embeddings are cached in data/rag2c/emb/ (gitignored). Nothing here reads dev or dev-test.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from audit_data import ROOT, load, norm  # noqa: E402

ENCODERS = {  # id: (revision, pooling, query prefix, passage prefix)
    "e5-base": ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a", "mean", "query: ", "passage: "),
    "bge-m3": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "cls", "", ""),
}
EMB = ROOT / "data/rag2c/emb"


@torch.no_grad()
def encode(name, texts, kind, bs=64, max_len=256):
    """L2-normalised float32 embeddings; cached by encoder, revision, kind and text hash"""
    mid, rev, pool, qp, pp = ENCODERS[name]
    texts = [(qp if kind == "query" else pp) + t for t in texts]
    h = hashlib.sha256(("\n".join(texts) + mid + rev + str(max_len)).encode()).hexdigest()[:16]
    f = EMB / f"{name}_{kind}_{h}.npy"
    if f.exists():
        return np.load(f)
    from transformers import AutoModel, AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    m = AutoModel.from_pretrained(mid, revision=rev).to(dev).eval()
    out, t0 = [], time.time()
    order = np.argsort([-len(t) for t in texts], kind="stable")  # longest first: memory problems show at once
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
        hs = m(**enc).last_hidden_state
        if pool == "cls":
            v = hs[:, 0]
        else:
            msk = enc["attention_mask"].unsqueeze(-1).to(hs.dtype)
            v = (hs * msk).sum(1) / msk.sum(1)
        out.append((idx, torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy()))
    E = np.zeros((len(texts), out[0][1].shape[1]), dtype=np.float32)
    for idx, v in out:
        E[idx] = v
    EMB.mkdir(parents=True, exist_ok=True)
    np.save(f, E)
    print(f"encoded {len(texts)} {kind} with {name} in {time.time() - t0:.0f}s -> {f.name}", flush=True)
    return E


def passages(rows, field):
    return [r["question"].strip() if field == "q" else f"{r['question'].strip()}\n{r['answer'].strip()}" for r in rows]


def topk(Q, P, k, exclude=None):
    """top-k by cosine (rows normalised); exclude: list of sets of indices per query"""
    idx, sim = [], []
    for i in range(0, len(Q), 512):
        s = Q[i:i + 512] @ P.T
        if exclude is not None:
            for r in range(s.shape[0]):
                s[r, list(exclude[i + r])] = -9
        t = np.argsort(-s, axis=1, kind="stable")[:, :k]
        idx.append(t), sim.append(np.take_along_axis(s, t, 1))
    return np.vstack(idx), np.vstack(sim)


def diagnose():
    """Train-only. Queries: 2,000 random train questions. Pool: all train, minus the query row and rows with the same
    normalised question (so exact duplicates cannot make a retriever look good). Measures, for the top-2 retrieved:
      ans_bs2   max BanglaBERT BERTScore F1 between a retrieved answer and the query's own answer (evidence usefulness)
      para_r2   among queries that have a paraphrase partner (different question, answer TF-IDF cosine >= 0.8):
                share whose partner is in the top 2
    reported on all queries and on 'none-like' queries (lexical top-1 question cosine < 0.8, as in the overlap protocol)."""
    sys.path.insert(0, str(ROOT / "src"))
    import evaluate as ev
    from build_rag import rowdot, tfidf
    tr = load("train")
    nq = [norm(r["question"]) for r in tr]
    rng = np.random.default_rng(7)
    qi = rng.choice(len(tr), 2000, replace=False)
    same = {}
    for j, q in enumerate(nq):
        same.setdefault(q, set()).add(j)
    excl = [same[nq[i]] for i in qi]  # contains the row itself
    qv, Tq = tfidf(nq)
    av, Ta = tfidf([norm(r["answer"]) for r in tr])
    lex_sim = (Tq[qi] @ Tq.T).toarray()
    for r, e in enumerate(excl):
        lex_sim[r, list(e)] = -9
    lex_top = np.argsort(-lex_sim, axis=1, kind="stable")[:, :2]
    none_like = np.take_along_axis(lex_sim, lex_top[:, :1], 1)[:, 0] < 0.8
    # paraphrase partners: answer near-identical, question not the same
    asim = (Ta[qi] @ Ta.T).toarray()
    partners = [set(np.where(asim[r] >= 0.8)[0]) - excl[r] for r in range(len(qi))]
    has_p = np.array([bool(p) for p in partners])
    systems = {"tfidf-q": lex_top}
    timing = {}
    for name in ENCODERS:
        for field in ("q", "qa"):
            t0 = time.time()
            P = encode(name, passages(tr, field), "passage")
            Q = encode(name, [tr[i]["question"].strip() for i in qi], "query")
            timing[f"{name}-{field}"] = round(time.time() - t0, 1)
            systems[f"{name}-{field}"] = topk(Q, P, 2, excl)[0]
    res = {"n_queries": len(qi), "none_like": int(none_like.sum()), "with_paraphrase_partner": int(has_p.sum()),
           "encode_seconds_incl_cache": timing, "systems": {}}
    for s, top in systems.items():
        cands = [tr[j]["answer"] for j in top.ravel()]
        refs = [tr[i]["answer"] for i in np.repeat(qi, 2)]
        f1 = np.array(ev.bertscore(cands, refs, "mps", batch_size=64)[2]).reshape(-1, 2).max(1)
        hit = np.array([bool(set(top[r]) & partners[r]) for r in range(len(qi))])
        res["systems"][s] = {"ans_bs2_all": round(float(f1.mean()), 4), "ans_bs2_none_like": round(float(f1[none_like].mean()), 4),
                             "para_r2": round(float(hit[has_p].mean()), 4),
                             "para_r2_none_like": round(float(hit[has_p & none_like].mean()), 4) if (has_p & none_like).any() else None}
        print(s, res["systems"][s], flush=True)
    p = ROOT / "results/phase2c/retriever_diagnostics.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    {"diagnose": diagnose}[sys.argv[1]]()
