"""Phase 2C analysis, frozen with the pre-registration (docs/phase2c/PREREGISTRATION.md) before any new generation.

    python scripts/p2c_report.py A=results/dev/m01_ansrep4 B=results/dev/knn1_train C=results/phase2b/dev/C@tfidf:2 \
        D=results/phase2c/dev/D@tfidf:4 E=results/phase2c/dev/E@dense:2 ...  [--shuf X-shuf=prefix@method_shuf:K ...]
NAME=prefix[@method:K]: prefix.json/.items.jsonl/.jsonl from src/evaluate.py; method:K = the context the system saw
(data/rag2c/<method>/dev.jsonl, or <method>_shuf / _mix4), used for the post-hoc ctx has/lacks-reference slice and copying.
Primary family: D, E, F, G minus C on overlap=none; paired bootstrap (unit = dev question, 10,000 resamples), two-sided
p, Holm over the family. Writes results/phase2c/report_dev.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audit_data import ROOT, load, norm  # noqa: E402
from build_rag import rowdot, tfidf  # noqa: E402

FAMILY = ["D", "E", "F", "G"]
B = 10000


def boot(d, rng):
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    p = min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))
    return {"n": len(d), "diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "p": round(float(p), 4)}


def holm(ps):
    order = sorted(ps, key=ps.get)
    adj, run = {}, 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - r) * ps[k]))
        adj[k] = round(run, 4)
    return adj


def degenerate(a):
    return len(re.findall(r"[\u0980-\u09FF]", a)) < 2


def main():
    specs = dict(s.split("=", 1) for s in sys.argv[1:] if "=" in s)
    dev = {r["id"]: r for r in load("dev")}
    ids = sorted(dev)
    flags = {k: json.load(open(ROOT / f"data/flags_{k}.json")) for k in ("dev", "semtwin_dev")}
    av, _ = tfidf([norm(r["answer"]) for r in load("train")])
    R = av.transform([norm(dev[i]["answer"]) for i in ids])
    sysd, ctxref, copied = {}, {}, {}
    for n, s in specs.items():
        prefix, _, ctx = s.partition("@")
        f1 = {json.loads(l)["id"]: json.loads(l)["f1"] for l in open(ROOT / f"{prefix}.items.jsonl")}
        ans = {json.loads(l)["id"]: json.loads(l)["answer"] for l in open(ROOT / f"{prefix}.jsonl", encoding="utf-8")}
        assert set(f1) == set(ids), f"{n}: not scored on the full dev set"
        meta = ROOT / f"{prefix}.meta.json"
        sysd[n] = {"f1": np.array([f1[i] for i in ids]), "overall": json.load(open(ROOT / f"{prefix}.json"))["overall"],
                   "degenerate": float(np.mean([degenerate(ans[i]) for i in ids])),
                   "seconds": json.load(open(meta)).get("seconds") if meta.exists() else None}
        if ctx:
            m, k = ctx.split(":")
            meth, _, var = m.partition("_")
            C = {json.loads(l)["id"]: json.loads(l)["ctx"][:int(k)] for l in open(ROOT / f"data/rag2c/{meth}/dev{'_' + var if var else ''}.jsonl", encoding="utf-8")}
            k = int(k)
            Cx = av.transform([norm(c[1]) for i in ids for c in C[i]])
            rep = np.repeat(np.arange(len(ids)), k)
            ctxref[n] = rowdot(R, rep, Cx, np.arange(Cx.shape[0])).reshape(-1, k).max(1) >= 0.8
            A = av.transform([norm(ans[i]) for i in ids])
            copied[n] = rowdot(A, rep, Cx, np.arange(Cx.shape[0])).reshape(-1, k).max(1) >= 0.8
    sl = {"all": np.ones(len(ids), bool)}
    for c in ("exact", "near", "none"):
        sl[f"overlap={c}"] = np.array([flags["dev"][i] == c for i in ids])
    for c in ("clean", "twin"):
        sl[f"none&semantic={c}"] = sl["overlap=none"] & np.array([flags["semtwin_dev"][i] == c for i in ids])
    for f in ("region", "category"):
        for v in sorted({dev[i][f] for i in ids}):
            sl[f"{f}={v}"] = np.array([dev[i][f] == v for i in ids])
    rng = np.random.default_rng(0)
    rep = {"systems": specs, "bootstrap": {"resamples": B, "unit": "dev question", "seed": 0},
           "overall": {n: {k: d["overall"][k] for k in ("bertscore_f1", "script_fidelity", "answer_words_mean")}
                       | {"degenerate_share": round(d["degenerate"], 4), "gen_seconds": d["seconds"]} for n, d in sysd.items()},
           "slice_f1": {s: {"n": int(m.sum())} | {n: round(float(d["f1"][m].mean()), 4) for n, d in sysd.items()} for s, m in sl.items()},
           "copied_share": {n: round(float(c.mean()), 4) for n, c in copied.items()},
           "ctx_has_ref_share": {n: round(float(c.mean()), 4) for n, c in ctxref.items()},
           "ctx_slices": {n: {f"{h}_ref": {"n": int(m.sum()), "f1": round(float(sysd[n]["f1"][m].mean()), 4),
                                            "C_f1_same_items": round(float(sysd["C"]["f1"][m].mean()), 4) if "C" in sysd else None}
                              for h, m in (("has", ctxref[n]), ("lacks", ~ctxref[n])) if m.any()} for n in ctxref},
           "primary": {}, "pairs": {}}
    fam = [x for x in FAMILY if x in sysd]
    none = sl["overlap=none"]
    for x in fam:
        rep["primary"][f"{x}-C"] = boot(sysd[x]["f1"][none] - sysd["C"]["f1"][none], rng)
    adj = holm({k: v["p"] for k, v in rep["primary"].items()})
    for k in rep["primary"]:
        rep["primary"][k]["p_holm"] = adj[k]
    pairs = [(x, "C") for x in fam] + [(x, "A") for x in fam + ["C"]] + [(x, "B") for x in fam + ["C"]]
    pairs += [(n.rsplit("-", 1)[0], n) for n in sysd if n.endswith(("-shuf", "-mix4")) and n.rsplit("-", 1)[0] in sysd]
    pairs += [(n, "C") for n in sysd if n.endswith("-mix4")]
    for a, b in pairs:
        if a in sysd and b in sysd:
            rep["pairs"][f"{a}-{b}"] = {s: boot(sysd[a]["f1"][m] - sysd[b]["f1"][m], rng)
                                       for s, m in sl.items() if (s == "all" or s.startswith(("overlap", "none&"))) and m.sum() >= 10}
    out = ROOT / "results/phase2c/report_dev.json"
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print("overall:", json.dumps(rep["overall"]))
    print("primary (none slice):", json.dumps(rep["primary"]))
    for k, v in rep["pairs"].items():
        print(f"  {k:12s}", *[f"{s}: {v[s]['diff']:+.4f} {v[s]['ci95']}" for s in ("all", "overlap=none", "none&semantic=clean") if s in v])


if __name__ == "__main__":
    main()
