"""Phase 2B retrieval corpus: the top-K most similar TRAIN QA pairs for every question.

    python scripts/build_rag.py            # writes data/rag/*.jsonl and results/phase2b/retrieval_audit.json

Retriever: char 3-5-gram TF-IDF cosine on normalised questions (the same one as the kNN-1 control in Phase 2A).
Context rows are stored most-similar first as [question, answer, similarity].

Train rows (used for fine-tuning) never see a context that leaks their target. A candidate is dropped when it is
  1. the row itself,
  2. any row with the same normalised question, whatever its answer,
  3. any row whose answer is near-identical to the target answer (answer TF-IDF cosine >= LEAK), whatever its question.
(2) and (3) together remove every near-duplicate group whose reference would hand the model the target. A paraphrased
or related question with a *different* answer stays: that is legitimate evidence. This is leave-one-group-out with the
group defined around each target, i.e. grouped cross-fitting with one fold per group.

Dev / dev-test rows: plain top-K from train by question similarity. Their references are never read to build
contexts; they are read afterwards, only for the audit numbers.
dev_shuf: every dev row gets the context of another, random dev row (a wrong-context control).
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).parent))
from audit_data import ROOT, load, norm, pct  # noqa: E402

K, CAND, LEAK = 3, 50, 0.8


def tfidf(fit_on):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, dtype=np.float32)
    return v, v.fit_transform(fit_on)


def top(Q, T, k):
    idx, sim = [], []
    for i in range(0, Q.shape[0], 500):
        s = (Q[i:i + 500] @ T.T).toarray()
        t = np.argsort(-s, axis=1, kind="stable")[:, :k]
        idx.append(t), sim.append(np.take_along_axis(s, t, 1))
    return np.vstack(idx), np.vstack(sim)


def rowdot(A, ia, B, ib):
    """cosine of A[ia[n]] and B[ib[n]] for every n (rows are L2-normalised)"""
    return np.asarray(A[ia].multiply(B[ib]).sum(1)).ravel()


CFG = ROOT / "configs/rag_train_ctx.json.gz"  # train contexts as row indices: Kaggle rebuilds the identical file


def write_train(tr, ctx, sims):
    import gzip
    p = ROOT / "data/rag/train.jsonl"
    p.parent.mkdir(exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for i, r in enumerate(tr):
            c = [[tr[j]["question"], tr[j]["answer"], round(x, 4)] for j, x in zip(ctx[i], sims[i])]
            f.write(json.dumps({**r, "ctx": c, "ctx_ids": [tr[j]["id"] for j in ctx[i]]}, ensure_ascii=False) + "\n")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if "--from-config" in sys.argv:  # Kaggle: rebuild exactly the audited train contexts
        import gzip
        c = json.loads(gzip.decompress(CFG.read_bytes()))
        print(json.dumps({"train": write_train(load("train"), c["idx"], c["sim"])}))
        return
    D = {s: load(s) for s in ("train", "dev", "dev_test")}
    tr = D["train"]
    Nq = {s: [norm(r["question"]) for r in D[s]] for s in D}
    qv, Tq = tfidf(Nq["train"])
    av, Ta = tfidf([norm(r["answer"]) for r in tr])
    out_dir = ROOT / "data/rag"
    out_dir.mkdir(exist_ok=True)
    audit, ctx_of = {"K": K, "candidates": CAND, "answer_leak_threshold": LEAK}, {}

    # ---- train: leakage-safe contexts
    idx, sim = top(Tq, Tq, CAND)
    n = len(tr)
    asim = rowdot(Ta, np.repeat(np.arange(n), CAND), Ta, idx.ravel()).reshape(n, CAND)
    dropped, ctx, sims = Counter(), [], {}
    for i in range(n):
        keep, ks = [], []
        for c, s, a in zip(idx[i], sim[i], asim[i]):
            why = "self" if c == i else "same_question" if Nq["train"][c] == Nq["train"][i] else "answer_leak" if a >= LEAK else None
            if why:
                dropped[why] += 1
            elif len(keep) < K:
                keep.append(int(c)), ks.append(float(s))
        assert keep, f"no context left for train row {i}"
        ctx.append(keep)
        sims[i] = ks
    sims = [[round(x, 4) for x in sims[i]] for i in range(n)]
    ctx_of["train"] = (ctx, sims)
    import gzip
    CFG.write_bytes(gzip.compress(json.dumps({"idx": ctx, "sim": sims}).encode(), mtime=0))
    audit["train_candidates_dropped"] = dict(dropped)
    audit["train_rows_with_fewer_than_K"] = sum(len(c) < K for c in ctx)

    # ---- dev / dev_test: plain top-K, no reference read
    for s in ("dev", "dev_test"):
        Q = qv.transform(Nq[s])
        i2, s2 = top(Q, Tq, K)
        ctx_of[s] = ([list(map(int, r)) for r in i2], {i: list(map(float, s2[i])) for i in range(len(i2))})

    # ---- write
    hashes = {}
    hashes["train"] = write_train(tr, *ctx_of["train"])
    for s in ("dev", "dev_test"):
        ctx, sims = ctx_of[s]
        p = out_dir / f"{s}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for i, r in enumerate(D[s]):
                c = [[tr[j]["question"], tr[j]["answer"], round(x, 4)] for j, x in zip(ctx[i], sims[i])]
                f.write(json.dumps({**r, "ctx": c, "ctx_ids": [tr[j]["id"] for j in ctx[i]]}, ensure_ascii=False) + "\n")
        hashes[s] = hashlib.sha256(p.read_bytes()).hexdigest()
    rng = np.random.default_rng(20261222)
    order = rng.permutation(len(D["dev"]))
    perm = np.empty_like(order)
    perm[order] = np.roll(order, -1)  # one cycle: no row keeps its own context
    dev_rows = [json.loads(l) for l in open(out_dir / "dev.jsonl", encoding="utf-8")]
    with open(out_dir / "dev_shuf.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(dev_rows):
            o = dev_rows[perm[i]]
            f.write(json.dumps({**r, "ctx": o["ctx"], "ctx_ids": o["ctx_ids"]}, ensure_ascii=False) + "\n")
    hashes["dev_shuf"] = hashlib.sha256((out_dir / "dev_shuf.jsonl").read_bytes()).hexdigest()
    audit["sha256"] = hashes

    # ---- audit (references read here, after contexts are fixed)
    for s in ("train", "dev", "dev_test", "dev_shuf"):
        rows = [json.loads(l) for l in open(out_dir / f"{s}.jsonl", encoding="utf-8")]
        ref = av.transform([norm(r["answer"]) for r in rows])
        ca = av.transform([norm(c[1]) for r in rows for c in r["ctx"]])
        k = np.array([len(r["ctx"]) for r in rows])
        cos = rowdot(ref, np.repeat(np.arange(len(rows)), k), ca, np.arange(ca.shape[0]))
        mx = np.maximum.reduceat(cos, np.r_[0, np.cumsum(k)[:-1]])
        top1q = np.array([r["ctx"][0][2] for r in rows])
        audit[s] = {"max_answer_cosine_ctx_vs_reference": pct(mx),
                    "share_ctx_contains_near_identical_answer": float((mx >= LEAK).mean()),
                    "top1_question_cosine": pct(top1q)}
    assert audit["train"]["share_ctx_contains_near_identical_answer"] == 0.0

    # ---- what is the train/dev overlap made of?
    a_all = av.transform([norm(r["answer"]) for r in tr])
    for s in ("dev", "dev_test"):
        flags = json.load(open(ROOT / f"data/flags_{s}.json"))
        rows = [json.loads(l) for l in open(out_dir / f"{s}.jsonl", encoding="utf-8")]
        ref = av.transform([norm(r["answer"]) for r in rows])
        byq = defaultdict(list)
        for j, q in enumerate(Nq["train"]):
            byq[q].append(j)
        kinds, comp = Counter(), {r["id"]: "none" for r in rows}
        for i, r in enumerate(rows):
            cls = flags[r["id"]]
            if cls == "none":
                continue
            if cls == "exact":  # best answer match among all train rows with the same question
                js = byq[Nq[s][i]]
                best = float(max(rowdot(ref, [i] * len(js), a_all, js)))
            else:
                best = float(rowdot(ref, [i], a_all, [tr_index(tr, r["ctx_ids"][0])])[0])
            comp[r["id"]] = f"{cls}|" + ("same_answer" if best >= LEAK else "related_answer" if best >= 0.5 else "different_answer")
            kinds[comp[r["id"]]] += 1
        audit[f"{s}_overlap_composition"] = dict(sorted(kinds.items()))
        json.dump(comp, open(ROOT / f"data/flags_comp_{s}.json", "w"))  # analysis slices only: built from references
    byq = defaultdict(list)
    for j, q in enumerate(Nq["train"]):
        byq[q].append(j)
    groups = [v for v in byq.values() if len(v) > 1]
    pair_cos = [float(rowdot(a_all, [g[0]] * (len(g) - 1), a_all, g[1:]).max()) for g in groups]
    audit["train_duplicate_questions"] = {"groups": len(groups), "rows": sum(map(len, groups)),
                                          "groups_with_near_identical_answer": int(sum(c >= LEAK for c in pair_cos))}
    p = ROOT / "results/phase2b/retrieval_audit.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(audit, indent=1, ensure_ascii=False) + "\n")
    print(p.read_text())


_POS = {}


def tr_index(tr, rid):
    if not _POS:
        _POS.update({r["id"]: j for j, r in enumerate(tr)})
    return _POS[rid]


if __name__ == "__main__":
    main()
