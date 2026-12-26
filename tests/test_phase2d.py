"""Phase 2D checks on SYNTHETIC inputs (test fixtures, not results). Run: .venv/bin/python -m pytest -q tests/test_phase2d.py"""
import json
import sys
from pathlib import Path

import pytest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DEV = [json.loads(l) for l in open(ROOT / "data/dev.jsonl", encoding="utf-8")]


@pytest.fixture(autouse=True)
def plan(tmp_path, monkeypatch):
    """no test may reach Kaggle or the real shared GPU plan"""
    import kaggle_account as ka

    def no_cli(args):
        raise AssertionError(f"a test called the real Kaggle CLI: {args}")
    f = tmp_path / "gpu_allocation.json"
    f.write_text(json.dumps({"runs": [{"project": "BLP", "run": "phase2d-pilot", "cap_h": 1.7, "state": "waiting"},
                                      {"project": "BLP", "run": "phase2d-full", "cap_h": 6, "state": "waiting"}]}))
    monkeypatch.setattr(ka, "SHARED", f)
    monkeypatch.setattr(ka, "cli", no_cli)
    monkeypatch.setattr(ka, "active_sessions", lambda: [])
    return f


def fake_run(d, gains):
    rng = np.random.default_rng(0)
    base = rng.uniform(0.4, 0.6, len(DEV))
    secs = {}
    for c, g in gains.items():
        f1 = base + g + (rng.normal(0, 0.002, len(DEV)) if c != "C0" else 0)
        with open(d / f"{c}.items.jsonl", "w") as f:
            f.writelines(json.dumps({"id": r["id"], "f1": float(x), "p": float(x) + 0.05, "r": float(x) - 0.05, "region": r["region"], "category": r["category"]}) + "\n" for r, x in zip(DEV, f1))
        with open(d / f"{c}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"id": r["id"], "answer": "ঢাকা বাংলাদেশের রাজধানী শহর"}, ensure_ascii=False) + "\n" for r in DEV)
        with open(d / f"{c}.tokens.jsonl", "w") as f:
            f.writelines(json.dumps({"id": r["id"], "answer_tokens": 20}) + "\n" for r in DEV)
        (d / f"{c}.json").write_text(json.dumps({"overall": {"bertscore_f1": float(f1.mean()), "bertscore_precision": 0.6, "bertscore_recall": 0.5,
                                                             "script_fidelity": 0.99, "answer_words_mean": 13}}))
        secs[c] = {"seconds": 100 if c != "B4" else 900}
    (d / "meta.json").write_text(json.dumps({"mode": "full", "complete": {c: True for c in gains}, "workers": {"0": secs, "1": secs}}))


def test_decision_rule_selects_only_a_clean_cheap_gain(tmp_path):
    from p2d_report import analyse
    fake_run(tmp_path, {"C0": 0, "M24": 0.02, "M46": 0.0, "B4": 0.03, "B4L2": -0.01, "E0": -0.01})
    rep = analyse(tmp_path, mac_c=None)
    assert rep["criteria"]["M24"]["pass"]
    assert not rep["criteria"]["M46"]["1_clean_gain"] and not rep["criteria"]["B4L2"]["pass"]
    assert not rep["criteria"]["B4"]["5_cost_le_4x_C0"]  # 9x the C0 time
    assert rep["selected"] == "M24"


def test_retains_c_when_nothing_passes(tmp_path):
    from p2d_report import analyse
    fake_run(tmp_path, {"C0": 0, "M24": 0.0, "M46": -0.02, "B4": 0.0, "B4L2": 0.0, "E0": 0.05})
    assert analyse(tmp_path, mac_c=None)["selected"] == "C0 (retain C)"


def test_hidden_test_contexts_use_questions_only_and_match_c(tmp_path, monkeypatch):
    q = tmp_path / "q.jsonl"
    q.write_text("".join(json.dumps({"id": r["id"], "lang": "bn", "question": r["question"]}, ensure_ascii=False) + "\n" for r in DEV[:40]))
    monkeypatch.setenv("INPUT", str(q))
    sys.path.insert(0, str(ROOT / "notebooks/kaggle"))
    import p2d
    got = p2d.predict_rows()
    old = [json.loads(l) for l in open(ROOT / "data/rag/dev.jsonl", encoding="utf-8")][:40]
    assert all("answer" not in g for g in got)
    assert [[c[:2] for c in g["ctx"]] for g in got] == [[c[:2] for c in o["ctx"]] for o in old]


def test_frozen_dev_contexts_rebuild_byte_identically(monkeypatch):
    monkeypatch.setenv("MODE", "full")
    sys.modules.pop("p2d", None)
    sys.path.insert(0, str(ROOT / "notebooks/kaggle"))
    import p2d
    assert len(p2d.dev_rows()) == len(DEV)  # dev_rows asserts the audited SHA-256 itself


def test_paper_tables_match_result_files(tmp_path, monkeypatch):
    import paper_tables as pt
    monkeypatch.setattr(pt, "OUT", tmp_path)
    pt.main()
    for f in ("main.tex", "retrieval.tex", "decoding.tex"):
        assert (tmp_path / f).read_text() == (ROOT / "paper/generated" / f).read_text(), f"{f} is stale: run scripts/paper_tables.py"


def test_paper_decoding_table_fills_from_a_report(tmp_path, monkeypatch):
    import paper_tables as pt
    from p2d_report import analyse
    fake_run(tmp_path, {"C0": 0, "M24": 0.02, "M46": 0.0, "B4": 0.0, "E0": -0.01})  # B4L2 not run
    (tmp_path / "report.json").write_text(json.dumps(analyse(tmp_path)))
    monkeypatch.setattr(pt, "OUT", tmp_path / "gen")
    monkeypatch.setattr(pt, "REPORT_2D", tmp_path / "report.json")
    pt.main()
    t = (tmp_path / "gen/decoding.tex").read_text()
    assert "pending" not in t and t.count("not run") == 1 and "+.0200" in t.replace("+.0199", "+.0200").replace("+.0201", "+.0200")


def test_submission_validator(tmp_path):
    import subprocess
    q = ROOT / "data/dev.jsonl"
    rows = [{"id": r["id"], "subtask": "2A", "lang": "bn", "answer": "ঢাকা", "model": "m"} for r in DEV]

    def code(rs):
        (tmp_path / "task.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
        return subprocess.run([sys.executable, str(ROOT / "scripts/validate_submission.py"), str(tmp_path / "task.jsonl"), "--questions", str(q)],
                              capture_output=True).returncode
    assert code(rows) == 0
    assert code(rows[:-1]) != 0 and code([{**rows[0], "answer": " "}] + rows[1:]) != 0 and code(rows + rows[:1]) != 0


def fake_pilot(d, secs=60, peak=9.0, c0_edits=0, commit=None):
    """a complete SYNTHETIC pilot folder and log"""
    import random

    from p2d import ADAPTER_SHA, CONDITIONS
    from p2d_pilot_check import COMMIT, REVISION
    mac = {r["id"]: r["answer"] for r in map(json.loads, open(ROOT / "results/phase2b/dev/C.jsonl", encoding="utf-8"))}
    rows = random.Random(0).sample(DEV, 160)
    for c in [*CONDITIONS, "E0"]:
        with open(d / f"{c}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"id": r["id"], "answer": "ভিন্ন" if c == "C0" and i < c0_edits else mac[r["id"]]}) + "\n" for i, r in enumerate(rows))
        (d / f"{c}.items.jsonl").write_text("".join(json.dumps({"id": r["id"], "f1": 0.123456}) + "\n" for r in rows))
        if c != "E0":
            (d / f"{c}.tokens.jsonl").write_text("".join(json.dumps({"id": r["id"], "answer_tokens": 30}) + "\n" for r in rows))
    w = {c: {"seconds": secs, "rows": 80, "done_before": 0, "stopped_by_budget": False, "peak_gb": peak} for c in CONDITIONS}
    (d / "meta.json").write_text(json.dumps({"mode": "pilot", "test": False, "conditions": CONDITIONS, "style": "rag2", "max_new": 160, "answer_no_repeat": 4,
                                             "bs": 16, "adapter_sha256": ADAPTER_SHA, "revision": REVISION, "commit": commit or COMMIT,
                                             "workers": {"0": w, "1": w}, "total_seconds": 500 + 5 * secs}))
    ev = [(200, "+ pip freeze > x\n"), (350, "gen 16/80 10s\n"), (340 + 5 * secs, "[gpu0] B4L2 {}\n"), (500 + 5 * secs, "last line\nDONE x\n")]
    (d / "k.log").write_text("[" + "\n,".join(json.dumps({"stream_name": "stdout", "time": t, "data": s}) for t, s in ev) + "]")
    return d


def test_pilot_check_go_and_each_no_go(tmp_path):
    from p2d_pilot_check import check

    def run(name, after=44, **kw):
        d = tmp_path / name
        d.mkdir()
        return check(fake_pilot(d, **kw), d / "k.log", 45, after)
    ok = run("ok")
    assert ok["recommendation"] == "GO", ok
    assert ok["measured"]["download_and_load_model_s"] == 140 and ok["measured"]["scoring_s"] == 160
    assert "0.123456" not in json.dumps(ok) and "f1" not in json.dumps(ok).lower()  # never shows a score
    bad = {"slow": ("5_runtime", {"secs": 200}), "mem": ("4_memory", {"peak": 12.5}), "base": ("3_baseline", {"c0_edits": 20}),
           "rev": ("1_revisions", {"commit": "0" * 40}), "quota": ("6_quota", {"after": 3})}
    for n, (k, kw) in bad.items():
        assert run(n, **kw)["recommendation"].startswith("NO-GO") and k in run(n + "2", **kw)["recommendation"], n


def test_pilot_log_plain_text_gives_the_same_times(tmp_path):
    from p2d_pilot_check import log_times
    fake_pilot(tmp_path)
    ev = json.loads((tmp_path / "k.log").read_text())
    (tmp_path / "plain.log").write_text("\n".join(f"{e['time']}.0s\t{n}\t{x}" for n, e in enumerate(ev) for x in e["data"].splitlines()))
    assert log_times(tmp_path / "plain.log") == log_times(tmp_path / "k.log") != {}
    assert None not in log_times(tmp_path / "k.log").values()


def test_numbers_in_the_paper_text_match_the_results():
    """tables are generated; this covers the effect sizes typed in the prose"""
    from paper_tables import J, ci, sg
    tex = " ".join((ROOT / "paper/main.tex").read_text(encoding="utf-8").split())
    dev, dt, c = J("results/phase2b/report_dev.json"), J("results/phase2b/report_dev_test.json"), J("results/phase2c/report_dev.json")
    post = J("results/phase2c/posthoc_ctxref.json")["F"]["neither"]
    want = {"C-A dev": ci(dev["pairs"]["C-A"]["all"]), "C-A dev-test": ci(dt["pairs"]["C-A"]["all"]), "C-A dev-test none": ci(dt["pairs"]["C-A"]["overlap=none"]),
            "C-B dev-test": ci(dt["pairs"]["C-B"]["all"]), "D-C dev": ci(dev["pairs"]["D-C"]["all"]), "F-F-mix4": ci(c["pairs"]["F-F-mix4"]["overlap=none"]),
            **{f"C-B dev-test {s}": ci(dt["pairs"]["C-B"][f"overlap={s}"]) for s in ("exact", "near", "none")},
            "F-C clean": ci(c["pairs"]["F-C"]["none&semantic=clean"]), "F-C primary": sg(c["primary"]["F-C"]["diff"]),
            "F-C twin": sg(c["pairs"]["F-C"]["none&semantic=twin"]["diff"]), "post hoc": ci(post)}
    # descriptive numbers
    sem, copy, diag = J("results/phase2c/semantic_audit.json"), J("results/phase2b/copy_analysis_dev.json")["C"], J("results/dev/m01.diag.json")
    flags = list(J("data/flags_dev.json").values())
    n = {k: flags.count(k) for k in ("exact", "near", "none")}
    pc = lambda x, d=1: f"{100 * x:.{d}f}\\%"  # noqa: E731
    d2 = lambda x: f"{x:.2f}".lstrip("0")  # noqa: E731
    base, led = J("results/phase2b/dev/C.json")["overall"], [json.loads(x) for x in open(ROOT / "experiments/gpu_ledger.jsonl")]
    twin = sem["none_rows_with_semantic_answer_twin_ge_0.95"]
    want |= {"exact": f"{pc(n['exact'] / len(flags))} of development", "near": pc(n["near"] / len(flags)), "none": pc(n["none"] / len(flags)),
             "overlap": f"{pc(1 - n['none'] / len(flags), 0)} of development questions are identical", "twin": f"({twin} questions, {pc(twin / n['none'], 0)})",
             "clean": f"otherwise ({n['none'] - twin})", "random": f"median cosine of {d2(sem['random_train_pair_cos']['answer']['median'])} and a "
             f"99th percentile of {d2(sem['random_train_pair_cos']['answer']['p99'])}", "loops": f"loops in {pc(diag['repetition_loop'])} of answers",
             "context": f"against {pc(copy['ctx_has_ref_share'])} for", "copies": f"against {pc(copy['copied_share'])})",
             "length": f"average {c['overall']['C']['answer_words_mean']:.0f} words against {J('results/data_audit.json')['dev']['answer_words']['mean']:.0f}",
             "recall": f"({d2(base['bertscore_recall'])} against {d2(base['bertscore_precision'])})",
             "holm": f"Holm $p{{=}}{c['primary']['F-C']['p_holm']:.3f}".replace("=}0.", "=}."),
             "gpu": f"{sum(x['gpu_h_charged'] or 0 for x in led if x['account'] == 'primary'):.2f} GPU-hours"}
    missing = {k: v for k, v in want.items() if v not in tex}
    assert not missing, missing


def test_fetch_the_run_and_apply_the_pilot_check(tmp_path, monkeypatch, capsys, plan):
    """p2d_remote.fetch with a faked CLI: waits for the run, unpacks it, reads the quota, applies the six checks"""
    import shutil

    import p2d_remote as pr
    src = tmp_path / "src/p2d_pilot"
    src.mkdir(parents=True)
    fake_pilot(src)
    log = (src / "k.log").read_text()
    (src / "k.log").unlink()
    z = shutil.make_archive(str(tmp_path / "p2d_pilot"), "zip", tmp_path / "src", "p2d_pilot")
    rep = {"mode": "pilot", "setup_test_only": False, "quota_before_h": 28.5, "wall_s": 1500}

    def cli(*a, **kw):
        if a[1] == "status":
            return 'me/run has status "KernelWorkerStatus.COMPLETE"'
        d = Path(a[a.index("-p") + 1])
        shutil.copy(z, d)
        (d / "run_report.json").write_text(json.dumps(rep))
        (d / "copy.log").write_text(log)
        return ""
    monkeypatch.setattr(pr, "k", cli)
    monkeypatch.setattr(pr.ka, "gpu_quota", lambda: (1.0, 29.9, 30.0, ""))  # more left than before: the week has reset
    scripts = [pr.ROOT / "data", pr.ROOT / "results/phase2b"]
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    (root / "data").symlink_to(scripts[0]), (root / "results/phase2b").symlink_to(scripts[1])
    monkeypatch.setattr(pr, "ROOT", root)
    pr.watch()
    r = json.loads((root / "results/phase2d/kaggle/p2d_pilot/pilot_check.json").read_text())
    assert r["recommendation"] == "GO", r["checks"]
    assert r["measured"]["quota_after_h"] == round(28.5 - 3000 / 3600, 2) and "estimate" in r["measured"]["quota_after_is"]
    assert "0.123456" not in capsys.readouterr().out
    monkeypatch.setattr(pr.ka, "gpu_quota", lambda: (2.3, 27.7, 30.0, ""))
    pr.fetch()
    r = json.loads((root / "results/phase2d/kaggle/p2d_pilot/pilot_check.json").read_text())
    assert r["measured"]["quota_after_h"] == 27.7 and r["measured"]["quota_after_is"] == "actual reading"
    row = json.loads(plan.read_text())["runs"][0]
    assert row["state"] == "done" and row["charged_h"] == 0.8
    assert len((root / "results/phase2d/kaggle/p2d_pilot/SHA256SUMS").read_text().splitlines()) == 3
    assert len(list((root / "kaggle_out").glob("*/*"))) == 2  # the second download did not replace the first
    rep["setup_test_only"] = True
    with pytest.raises(SystemExit):
        pr.fetch()


def test_pilot_launch_guards(tmp_path, monkeypatch, plan):
    """nothing is pushed without approval, before the set-up test, with too little quota, too early, or twice"""
    import p2d_remote as pr
    (tmp_path / "experiments").mkdir()
    led = tmp_path / "experiments/gpu_ledger.jsonl"
    led.write_text('{"kernel": "M01"}\n')
    pushed, st = [], {"rem": 30.0, "state": "COMPLETE", "early": False}

    def start(now):
        if st["early"]:
            raise SystemExit("too early")
    monkeypatch.setattr(pr, "ROOT", tmp_path)
    monkeypatch.setattr(pr.ka, "verify", lambda: pr.ka.ACCOUNT)
    monkeypatch.setattr(pr.ka, "check_start", start)
    monkeypatch.setattr(pr.ka, "gpu_quota", lambda: (0.0, st["rem"], 30.0, ""))
    monkeypatch.setattr(pr, "k", lambda *a, **kw: st["state"])
    monkeypatch.setattr(pr, "push", lambda nb, gpu, timeout: pushed.append((nb, gpu, timeout)))
    pr.launch("")
    monkeypatch.setattr(pr.ka, "active_sessions", lambda: st.get("busy", []))
    for bad in ({"rem": 1.9}, {"state": "RUNNING"}, {"early": True}, {"busy": ["other/run"]}):
        old = dict(st)
        st.update(bad)
        with pytest.raises(SystemExit):
            pr.launch("ok")
        st.clear(), st.update(old)
    assert not pushed and len(led.read_text().splitlines()) == 1
    pr.launch("owner, test")
    assert json.loads(plan.read_text())["runs"][0]["state"] == "running"
    with pytest.raises(SystemExit):
        pr.launch("owner, test")
    monkeypatch.setattr(pr, "check_dataset", lambda ref: None)
    st["rem"] = 5.9
    with pytest.raises(SystemExit):  # the full run needs 6 h
        pr.launch("ok", "full")
    st["rem"] = 30.0
    pr.launch("owner, test", "full")
    with pytest.raises(SystemExit):
        pr.launch("owner, test", "full")
    assert [r["state"] for r in json.loads(plan.read_text())["runs"]] == ["running", "running"] and len(pushed) == 2
    for (nb, gpu, timeout), changed in zip(pushed, (["QUOTA_BEFORE = 30.0"], ["QUOTA_BEFORE = 30.0", 'MODE = "full"'])):
        orig, now = json.loads(pr.NB.read_text())["cells"], nb["cells"]
        diff = [y for a, b in zip(orig, now) for x, y in zip("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines()) if x != y]
        assert gpu and len(diff) == len(changed) and all(d.startswith(c) for d, c in zip(diff, changed))
        assert 2 * timeout / 3600 <= 6  # the approved ceiling, even at 2x wall time


def test_full_launch_waits_for_the_other_project(monkeypatch, plan):
    import p2d_remote as pr
    d = json.loads(plan.read_text())
    d["runs"].append({"project": "RETECO", "run": "x", "cap_h": 3.5, "state": "running"})
    plan.write_text(json.dumps(d))
    busy, naps = [["me/other"]], []

    def sleep(s):
        naps.append(s)
        if len(naps) == 2:  # released in the plan, but its session is still listed
            d["runs"][-1]["state"] = "done"
            plan.write_text(json.dumps(d))
        if len(naps) == 4:
            busy[0] = []
    monkeypatch.setattr(pr.time, "sleep", sleep)
    monkeypatch.setattr(pr.ka, "active_sessions", lambda: busy[0])
    monkeypatch.setattr(pr.ka, "gpu_quota", lambda: (1.0, 44.0, 45.0, ""))
    pr.wait_for_slot()
    assert naps == [300] * 4 + [90]  # then two equal quota readings


def test_length_compliance(tmp_path):
    from p2d_compliance import analyse
    fake_run(tmp_path, {"C0": 0, "M24": 0.02, "M46": 0.0, "B4": 0.0, "B4L2": 0.0, "E0": 0.0})
    with open(tmp_path / "M24.tokens.jsonl", "w") as f:  # C0 always has 20 tokens; every second M24 answer reaches 24
        f.writelines(json.dumps({"id": r["id"], "answer_tokens": 30 if i % 2 else 20}) + "\n" for i, r in enumerate(DEV))
    with open(tmp_path / "M24.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"id": r["id"], "answer": "ঢাকা বাংলাদেশের রাজধানী শহর" + " এবং বড় শহর" * (i % 2)}) + "\n" for i, r in enumerate(DEV))
    r = analyse(tmp_path)
    m = r["compliance"]["all"]["M24"]
    assert m["share_ge_24"]["share"] == 0.4997 and m["share_ge_46"]["share"] == 0 and m["tokens_minus_C0"]["diff"] == round(10 * 941 / 1883, 4)
    assert m["eligible"] == {"n": 1883, "reached": 941, "longer_but_short": 0, "same_text_as_C0": 942, "changed_not_longer": 0}
    e = r["exploratory"]["M24"]
    assert e["C0_already_long_enough"] is None and abs(e["C0_shorter_than_minimum"]["diff"] - 0.02) < 0.001


def test_notebook_stops_early_on_wrong_gpu_or_quota():
    cells = ["".join(c["source"]) for c in json.load(open(ROOT / "notebooks/kaggle/p2d_collaborator.ipynb"))["cells"] if c["cell_type"] == "code"]
    from p2d_pilot_check import COMMIT
    assert COMMIT in cells[0] and 'MODE = "pilot"' in cells[0]
    guard = cells[1][cells[1].index("if GPUS:"):]
    t4 = ["Tesla T4, 15360 MiB"] * 2
    for gpus, q in ((["Tesla P100"], 20), (t4[:1], 20), (t4, None), (t4, 1.5)):
        with pytest.raises(AssertionError):
            exec(guard, {"GPUS": gpus, "QUOTA_BEFORE": q, "MIN_QUOTA": 2})
    exec(guard, {"GPUS": t4, "QUOTA_BEFORE": 2, "MIN_QUOTA": 2})
    exec(guard, {"GPUS": [], "QUOTA_BEFORE": None, "MIN_QUOTA": 2})


def test_shared_gpu_plan_protects_the_other_project(tmp_path, monkeypatch):
    import kaggle_account as ka
    f = tmp_path / "plan.json"
    monkeypatch.setattr(ka, "SHARED", f)
    monkeypatch.setattr(ka, "gpu_quota", lambda: (0.0, 5.5))
    with pytest.raises(SystemExit):  # no plan, no run
        ka.shared("phase2d-pilot", need=2)

    def plan(state, cap=3.5):
        f.write_text(json.dumps({"runs": [{"project": "BLP", "run": "phase2d-pilot", "cap_h": 1.7, "state": "waiting"},
                                          {"project": "RETECO", "run": "x", "cap_h": cap, "state": state}]}))
    plan("waiting")
    ka.shared("phase2d-pilot", need=2)  # 5.5 - 3.5 = 2: just enough
    for state, cap in (("running", 0), ("waiting", 3.6)):
        plan(state, cap)
        with pytest.raises(SystemExit):
            ka.shared("phase2d-pilot", need=2)
    ka.shared("phase2d-pilot", state="running")
    rows = json.loads(f.read_text())["runs"]
    assert rows[0]["state"] == "running" and rows[1]["state"] == "waiting" and rows[1]["cap_h"] == 3.6  # only our row changes
