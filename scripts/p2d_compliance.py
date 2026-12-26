"""Did the decoding conditions change the answer length? Added on 2026-12-26, after the pilot and BEFORE any full-run output
existed (docs/phase2d/FULL_RUN_ADDENDUM.md). It cannot change the frozen decision of scripts/p2d_report.py.

    python scripts/p2d_compliance.py results/phase2d/kaggle/p2d_full
Length = the final answer after clean-up, re-tokenized with the generator tokenizer. Writes <dir>/compliance.json. No model is loaded.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from p2c_report import boot
from p2d_report import FAMILY, PRIMARY, ROOT, load

MIN = {"M24": 24, "M46": 46}


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return {"share": round(p, 4), "ci95": [round(float(c - h), 4), round(float(c + h), 4)]}


def analyse(d):
    d, rng = Path(d), np.random.default_rng(0)
    S = {c: load(d, c) for c in ["C0", *FAMILY] if (d / f"{c}.items.jsonl").exists()}
    ids = sorted(S["C0"][0])
    flags, sem = json.load(open(ROOT / "data/flags_dev.json")), json.load(open(ROOT / "configs/flags_semtwin_dev.json"))
    clean = np.array([flags[i] == "none" and sem[i] == "clean" for i in ids])
    T = {c: np.array([v[2][i] for i in ids]) for c, v in S.items()}
    A = {c: np.array([v[1][i].strip() for i in ids], dtype=object) for c, v in S.items()}
    X = {m: {c: np.array([v[0][i][m] for i in ids]) for c, v in S.items()} for m in ("f1", "p", "r")}
    out = {"n": len(ids), "compliance": {}, "secondary_precision_recall": {}, "exploratory": {}}
    for s, m in (("all", np.ones(len(ids), bool)), (PRIMARY, clean)):
        out["compliance"][s] = {}
        for c in S:
            t = T[c][m]
            r = {"n": len(t), "tokens_mean": round(float(t.mean()), 2), "tokens_p25_p50_p75": [float(x) for x in np.percentile(t, [25, 50, 75])],
                 "share_ge_24": wilson(int((t >= 24).sum()), len(t)), "share_ge_46": wilson(int((t >= 46).sum()), len(t))}
            if c != "C0":
                r["tokens_minus_C0"] = boot((t - T["C0"][m]).astype(float), rng)
                r["share_same_text_as_C0"] = round(float((A[c][m] == A["C0"][m]).mean()), 4)
            if c in MIN:  # questions that the minimum was meant to change
                e, same = m & (T["C0"] < MIN[c]), A[c] == A["C0"]
                hit = T[c] >= MIN[c]
                longer = T[c] > T["C0"]
                r["eligible"] = {"n": int(e.sum()), "reached": int((e & hit).sum()), "longer_but_short": int((e & ~hit & ~same & longer).sum()),
                                 "same_text_as_C0": int((e & same).sum()), "changed_not_longer": int((e & ~hit & ~same & ~longer).sum())}
            out["compliance"][s][c] = r
    for c in S:
        if c == "C0":
            continue
        f = X["f1"][c] - X["f1"]["C0"]
        sd = f[clean].std(ddof=1)
        out["secondary_precision_recall"][c] = {"precision_minus_C0": boot((X["p"][c] - X["p"]["C0"])[clean], rng),
                                                "recall_minus_C0": boot((X["r"][c] - X["r"]["C0"])[clean], rng),
                                                "f1_standardized_paired_effect_dz": round(float(f[clean].mean() / sd), 4) if sd else None}
        if c in MIN:
            short, hit = T["C0"] < MIN[c], T[c] >= MIN[c]
            b = lambda m: boot(f[m], rng) if m.sum() > 1 else None  # noqa: B023,E731
            out["exploratory"][c] = {"C0_shorter_than_minimum": b(clean & short), "C0_already_long_enough": b(clean & ~short),
                                     "NOT_CAUSAL_short_C0_and_reached": b(clean & short & hit), "NOT_CAUSAL_short_C0_not_reached": b(clean & short & ~hit)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    a = ap.parse_args()
    if json.load(open(Path(a.dir) / "meta.json"))["mode"] != "full":
        raise SystemExit("full run only: pilot scores stay unopened")
    r = analyse(a.dir)
    (Path(a.dir) / "compliance.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
