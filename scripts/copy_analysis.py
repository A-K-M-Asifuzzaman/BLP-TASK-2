"""How much do systems copy their retrieved context, and does copying explain the score?

    python scripts/copy_analysis.py A=results/dev/m01_ansrep4:dev C=results/phase2b/dev/C:dev F=results/phase2b/dev/F:dev_shuf ...
For each system: the answer's max char-TF-IDF cosine to the context answers it saw (or would have seen; for systems
without context the rag/dev context is used as a yardstick). copied = cosine >= 0.8. Also BERTScore F1 split by copied,
and by whether the context contains a near-identical reference answer ("ctx_has_ref", built from references: analysis only).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audit_data import ROOT, load, norm  # noqa: E402
from build_rag import rowdot, tfidf  # noqa: E402

av, _ = tfidf([norm(r["answer"]) for r in load("train")])
out = {}
for spec in sys.argv[1:]:
    name, rest = spec.split("=", 1)
    prefix, ctxsplit = rest.split(":")
    ctx = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / f"data/rag/{ctxsplit}.jsonl", encoding="utf-8")}
    ans = {json.loads(l)["id"]: json.loads(l)["answer"] for l in open(ROOT / f"{prefix}.jsonl", encoding="utf-8")}
    f1 = {json.loads(l)["id"]: json.loads(l)["f1"] for l in open(ROOT / f"{prefix}.items.jsonl")}
    ids = sorted(ans)
    k = 2  # the systems saw the 2 most similar pairs
    A = av.transform([norm(ans[i]) for i in ids])
    Cx = av.transform([norm(c[1]) for i in ids for c in ctx[i]["ctx"][:k]])
    R = av.transform([norm(ctx[i]["answer"]) for i in ids])
    rep = np.repeat(np.arange(len(ids)), k)
    copy = rowdot(A, rep, Cx, np.arange(Cx.shape[0])).reshape(-1, k).max(1)
    has = rowdot(R, rep, Cx, np.arange(Cx.shape[0])).reshape(-1, k).max(1) >= 0.8
    F = np.array([f1[i] for i in ids])
    c = copy >= 0.8
    out[name] = {"copied_share": round(float(c.mean()), 4),
                 "f1_copied": round(float(F[c].mean()), 4) if c.any() else None,
                 "f1_not_copied": round(float(F[~c].mean()), 4),
                 "ctx_has_ref_share": round(float(has.mean()), 4),
                 "f1_ctx_has_ref": round(float(F[has].mean()), 4), "f1_ctx_lacks_ref": round(float(F[~has].mean()), 4),
                 "copied_share_when_ctx_has_ref": round(float(c[has].mean()), 4),
                 "copied_share_when_ctx_lacks_ref": round(float(c[~has].mean()), 4)}
    print(name, out[name])
    if ctxsplit == "dev":  # same flags for every system that saw the true context
        json.dump({i: ("has_ref" if h else "lacks_ref") for i, h in zip(ids, has)}, open(ROOT / "data/flags_ctxref_dev.json", "w"))
p = ROOT / "results/phase2b/copy_analysis_dev.json"
p.write_text(json.dumps(out, indent=1) + "\n")
