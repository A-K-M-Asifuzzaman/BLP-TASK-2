"""Apply docs/phase2d/PILOT_GO_NO_GO.md to a downloaded pilot. Prints no score: pilot scores must not influence anything.

    python scripts/p2d_pilot_check.py results/phase2d/kaggle/p2d_pilot --log kernel.log --quota-before 45 --quota-after 44.2
Writes <dir>/pilot_check.json. Light: no model is loaded.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "notebooks/kaggle"), str(ROOT / "src")]
COMMIT, REVISION = "4ec136260945e56e78fbbe837b13287100a26b6a", "ce14af760eff9f6eeed2c44d35266e2e038b688a"
FULL_N, PILOT_N, BUDGET, MARGIN, MEM_EXTRA, MEM_MAX, CHARGE_MAX = 1883, 160, 9000, 0.85, 1.4, 13.5, 6.0


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def log_times(path):
    """setup, model loading and scoring seconds from a Kaggle log (JSON events with a 'time' in seconds)"""
    ev = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        plain = re.match(r"([\d.]+)s\s+(?:\d+\s+)?(.*)", line)  # copied from the page: "12.3s 4 text"
        line = line.strip("[],")
        if line.startswith('{"'):
            ev.append(json.loads(line))
        elif plain:
            ev.append({"time": float(plain[1]), "data": plain[2]})
    first = lambda rx: next(((e["time"], re.search(rx, e["data"])) for e in ev if re.search(rx, e["data"])), None)  # noqa: E731
    pip, gen, done = first(r"\+ pip freeze"), first(r"gen \d+/\d+ (\d+)s"), first(r"(?m)^DONE ")
    last = max((e["time"] for e in ev if re.search(r"\[gpu\d\] ", e["data"])), default=None)
    return {"setup_s": pip and round(pip[0]), "download_and_load_model_s": pip and gen and round(gen[0] - float(gen[1].group(1)) - pip[0]),
            "scoring_s": done and last and round(done[0] - last)}


def check(d, log=None, before=None, after=None):
    from p2c_report import degenerate
    from p2d import ADAPTER_SHA, CONDITIONS
    from p2d_report import repetitive
    d = Path(d)
    m = json.load(open(d / "meta.json"))
    dev = [r["id"] for r in jl(ROOT / "data/dev.jsonl")]
    want = {dev[i] for i in random.Random(0).sample(range(len(dev)), PILOT_N)}
    names = [*CONDITIONS, "E0"]
    ans = {c: {r["id"]: r["answer"] for r in jl(d / f"{c}.jsonl")} if (d / f"{c}.jsonl").exists() else {} for c in names}
    toks = {c: {r["id"]: r["answer_tokens"] for r in jl(d / f"{c}.tokens.jsonl")} if (d / f"{c}.tokens.jsonl").exists() else {} for c in CONDITIONS}
    W = list(m["workers"].values())
    chk = {"1_revisions": m["mode"] == "pilot" and not m["test"] and m["commit"] == COMMIT and m["adapter_sha256"] == ADAPTER_SHA
           and m["revision"] == REVISION and m["conditions"] == CONDITIONS
           and (m["style"], m["max_new"], m["answer_no_repeat"], m["bs"]) == ("rag2", 160, 4, 16) and set(ans["C0"]) == want}
    chk["2_complete"] = all(set(ans[c]) == want and (d / f"{c}.items.jsonl").exists() for c in names) \
        and not any(w[c]["stopped_by_budget"] for w in W for c in CONDITIONS)
    mac = {r["id"]: r["answer"] for r in jl(ROOT / "results/phase2b/dev/C.jsonl")}
    same = float(np.mean([ans["C0"].get(i, "").strip() == mac[i].strip() for i in want]))
    chk["3_baseline_identical"] = same >= 0.90
    peak = max(w[c]["peak_gb"] for w in W for c in CONDITIONS)
    chk["4_memory"] = peak + MEM_EXTRA <= MEM_MAX
    scale = FULL_N / PILOT_N
    gen = {c: max(w[c]["seconds"] for w in W) for c in CONDITIONS}
    t = log_times(log) if log else {}
    slowest = max(sum(w[c]["seconds"] for c in CONDITIONS) for w in W)
    overhead = m["total_seconds"] - slowest  # setup + loading + scoring
    score = t.get("scoring_s") if t.get("scoring_s") is not None else overhead  # without a log: assume the worst
    end_gen = overhead - (score if t.get("scoring_s") is not None else 0) + slowest * scale
    wall = end_gen + score * scale
    charge = 2 * wall / 3600
    chk["5_runtime"] = end_gen <= MARGIN * BUDGET
    chk["6_quota"] = charge <= CHARGE_MAX and after is not None and after >= CHARGE_MAX
    diag = {c: {"seconds_per_gpu": [w[c]["seconds"] for w in W], "peak_gb": max(w[c]["peak_gb"] for w in W),
                "answer_tokens_median": float(np.median(list(toks[c].values()))) if toks[c] else None,
                "cut_off_share": round(float(np.mean([v >= 155 for v in toks[c].values()])), 4) if toks[c] else None,
                "below_minimum_share": round(float(np.mean([v < CONDITIONS[c]["min_new_tokens"] for v in toks[c].values()])), 4)
                if toks[c] and "min_new_tokens" in CONDITIONS[c] else None,
                "repetition_share": round(float(np.mean([repetitive(a) for a in ans[c].values()])), 4) if ans[c] else None,
                "degenerate_share": round(float(np.mean([degenerate(a) for a in ans[c].values()])), 4) if ans[c] else None} for c in CONDITIONS}
    return {"recommendation": "GO" if all(chk.values()) else "NO-GO: " + ", ".join(k for k, v in chk.items() if not v),
            "checks": {k: bool(v) for k, v in chk.items()},
            "measured": {"C0_identical_to_mac_C": round(same, 4), "peak_gb": peak, "pilot_wall_s": m["total_seconds"], **t,
                         "quota_before_h": before, "quota_after_h": after,
                         "pilot_charge_h": round(before - after, 2) if None not in (before, after) else None},
            "full_run_projection": {"seconds_by_condition": {c: round(s * scale) for c, s in gen.items()}, "generation_ends_s": round(end_gen),
                                    "wall_s": round(wall), "gpu_h_charged": round(charge, 2)},
            "diagnostics_not_used_for_the_decision": diag}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("dir"), a.add_argument("--log"), a.add_argument("--quota-before", type=float), a.add_argument("--quota-after", type=float)
    a = a.parse_args()
    r = check(a.dir, a.log, a.quota_before, a.quota_after)
    (Path(a.dir) / "pilot_check.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
