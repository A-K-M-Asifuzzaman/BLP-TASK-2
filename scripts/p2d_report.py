"""Phase 2D analysis of a downloaded Kaggle output folder (runs on the Mac; light: no model is loaded).
Frozen with docs/phase2d/PREREGISTRATION.md before any Phase 2D generation.

    python scripts/p2d_report.py results/phase2d/kaggle/p2d_full [--mac-c results/phase2b/dev/C]
Reads <dir>/{C0,M24,M46,B4,B4L2,E0}.{items.jsonl,jsonl,json}, <c>.tokens.jsonl, meta.json.
Primary: X - C0 on overlap=none & semantic=clean, X in {M24, M46, B4, B4L2}; paired bootstrap (unit = question,
10,000 resamples), two-sided p, Holm. Writes <dir>/report.json and prints the decision table.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p2c_report import boot, degenerate, holm  # noqa: E402  (same bootstrap and Holm as Phase 2C)

FAMILY = ["M24", "M46", "B4", "B4L2"]
PRIMARY = "none&semantic=clean"


def repetitive(a):
    w = a.split()
    return len(w) >= 8 and Counter(w).most_common(1)[0][1] / len(w) >= 0.3


def load(d, c):
    items = {x["id"]: x for x in map(json.loads, open(d / f"{c}.items.jsonl"))}
    ans = {x["id"]: x["answer"] for x in map(json.loads, open(d / f"{c}.jsonl", encoding="utf-8"))}
    tk = d / f"{c}.tokens.jsonl"
    toks = {x["id"]: x["answer_tokens"] for x in map(json.loads, open(tk))} if tk.exists() else {}
    return items, ans, toks, json.load(open(d / f"{c}.json"))["overall"]


def analyse(d, mac_c=None, flags=None, sem=None):
    d = Path(d)
    meta = json.load(open(d / "meta.json"))
    sys_ = {c: load(d, c) for c in ["C0", *FAMILY, "E0"] if (d / f"{c}.items.jsonl").exists()}
    assert "C0" in sys_ and "E0" in sys_, "C0 and E0 are required"
    ids = sorted(sys_["C0"][0])
    assert all(set(v[0]) == set(ids) for v in sys_.values()), "conditions scored on different questions"
    flags = flags or json.load(open(ROOT / "data/flags_dev.json"))
    sem = sem or json.load(open(ROOT / "configs/flags_semtwin_dev.json"))
    meta_rows = sys_["C0"][0]
    sl = {"all": np.ones(len(ids), bool)}
    for c in ("exact", "near", "none"):
        sl[f"overlap={c}"] = np.array([flags[i] == c for i in ids])
    for c in ("clean", "twin"):
        sl[f"none&semantic={c}"] = sl["overlap=none"] & np.array([sem[i] == c for i in ids])
    for f in ("region", "category"):
        for v in sorted({meta_rows[i][f] for i in ids}):
            sl[f"{f}={v}"] = np.array([meta_rows[i][f] == v for i in ids])
    F = {c: np.array([v[0][i]["f1"] for i in ids]) for c, v in sys_.items()}
    secs = {c: sum(w.get(c, {}).get("seconds", 0) for w in meta["workers"].values()) for c in sys_ if c != "E0"}
    q = {}
    for c, (items, ans, toks, ov) in sys_.items():
        a = [ans[i] for i in ids]
        q[c] = {"bertscore_f1": round(ov["bertscore_f1"], 4), "precision": round(ov["bertscore_precision"], 4),
                "recall": round(ov["bertscore_recall"], 4), "script_fidelity": round(ov["script_fidelity"], 4),
                "words_mean": round(ov["answer_words_mean"], 2),
                "degenerate_share": round(float(np.mean([degenerate(x) for x in a])), 4),
                "repetition_share": round(float(np.mean([repetitive(x) for x in a])), 4),
                "truncated_share": round(float(np.mean([toks[i] >= 155 for i in ids])), 4) if toks else None,
                "gen_seconds_both_gpus": secs.get(c)}
    rng = np.random.default_rng(0)
    rep = {"dir": str(d), "n": len(ids), "mode": meta["mode"], "complete": meta["complete"], "quality": q,
           "slice_f1": {s: {"n": int(m.sum())} | {c: round(float(F[c][m].mean()), 4) for c in F} for s, m in sl.items() if m.any()},
           "primary": {}, "pairs": {}, "criteria": {}}
    fam = [x for x in FAMILY if x in F]
    pm = sl[PRIMARY]
    for x in fam:
        rep["primary"][f"{x}-C0"] = boot(F[x][pm] - F["C0"][pm], rng)
    adj = holm({k: v["p"] for k, v in rep["primary"].items()}) if fam else {}
    for k in rep["primary"]:
        rep["primary"][k]["p_holm"] = adj[k]
    for x in fam + ["E0"]:
        for b in ("C0", "E0"):
            if x != b:
                rep["pairs"][f"{x}-{b}"] = {s: boot(F[x][sl[s]] - F[b][sl[s]], rng) for s in ("all", "overlap=none", PRIMARY, "none&semantic=twin")}
    c0 = q["C0"]
    for x in fam:
        p, e, ov, no = rep["primary"][f"{x}-C0"], rep["pairs"][f"{x}-E0"][PRIMARY], rep["pairs"][f"{x}-C0"]["all"], rep["pairs"][f"{x}-C0"]["overlap=none"]
        qx = q[x]
        crit = {"1_clean_gain": p["diff"] > 0 and p["p_holm"] < 0.05,
                "2_no_degradation": ov["ci95"][0] > -0.005 and no["ci95"][0] > -0.005,
                "3_beats_free_length_E0": e["ci95"][0] > 0,
                "4_bangla_quality": qx["script_fidelity"] >= c0["script_fidelity"] - 0.005 and qx["degenerate_share"] <= c0["degenerate_share"] + 0.01
                and qx["repetition_share"] <= c0["repetition_share"] + 0.02
                and (qx["truncated_share"] is None or qx["truncated_share"] <= c0["truncated_share"] + 0.02),
                "5_cost_le_4x_C0": bool(secs.get(x) is not None and secs["C0"] and secs[x] <= 4 * secs["C0"])}
        crit["pass"] = all(crit.values())
        rep["criteria"][x] = crit
    passing = sorted((x for x in fam if rep["criteria"][x]["pass"]), key=lambda x: -rep["primary"][f"{x}-C0"]["diff"])
    if passing:  # within 0.001 of the best: the cheaper one
        best = rep["primary"][f"{passing[0]}-C0"]["diff"]
        near = [x for x in passing if best - rep["primary"][f"{x}-C0"]["diff"] <= 0.001]
        sel = min(near, key=lambda x: secs[x])
    else:
        sel = None
    rep["selected"] = sel or "C0 (retain C)"
    if meta["mode"] == "pilot":
        rep["selected"] = "n/a: pilot is never used for selection"
    if mac_c:
        mi = {x["id"]: x for x in map(json.loads, open(ROOT / f"{mac_c}.items.jsonl"))}
        ma = {x["id"]: x["answer"] for x in map(json.loads, open(ROOT / f"{mac_c}.jsonl", encoding="utf-8"))}
        if set(ids) <= set(mi):
            rep["parity_C0_T4_vs_C_mac"] = {"f1_diff": boot(F["C0"] - np.array([mi[i]["f1"] for i in ids]), rng),
                                            "identical_answers": round(float(np.mean([sys_["C0"][1][i].strip() == ma[i].strip() for i in ids])), 4)}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"), ap.add_argument("--mac-c", default="results/phase2b/dev/C")
    a = ap.parse_args()
    rep = analyse(a.dir, a.mac_c)
    (Path(a.dir) / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: rep[k] for k in ("n", "mode", "complete", "selected")}, indent=1))
    for c, v in rep["quality"].items():
        print(f"  {c:5s}", v)
    for k, v in rep["primary"].items():
        print(f"  primary {k}: {v}")
    for x, v in rep["criteria"].items():
        print(f"  criteria {x}: {v}")


if __name__ == "__main__":
    main()
