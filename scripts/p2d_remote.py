"""Phase 2D on the authorized Kaggle account (scripts/kaggle_account.py), without file transfers.

    python scripts/p2d_remote.py publish            # private model dataset + private notebook, set-up test on CPU (no quota)
    python scripts/p2d_remote.py launch --go "who approved, when"   # the pilot on GPU T4 x2; without --go it only checks
    python scripts/p2d_remote.py status
    python scripts/p2d_remote.py watch              # wait for the run, download it, apply the six pilot checks
Full run: add --mode full. `launch --mode full --wait` first waits until the other project has released the GPU.
"""
import argparse
import datetime as dt
import json
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "notebooks/kaggle")]
import kaggle_account as ka  # noqa: E402
from make_handoff import NOTICE, sha  # noqa: E402

DATASET, KERNEL = "blp-m01-epoch1", "blp-phase-2d-decoding-run"
ROW = {"pilot": "phase2d-pilot", "full": "phase2d-full"}  # our rows in the shared GPU plan
NEED = {"pilot": 2, "full": 6}  # GPU-hours that must be left (as MIN_QUOTA in the notebook)
TIMEOUT = {"pilot": 7200, "full": 10800}  # Kaggle ends the session: 3 h at up to 2x wall time is the approved 6 GPU-h
NB = ROOT / "notebooks/kaggle/p2d_collaborator.ipynb"
k = lambda *a, **kw: ka.run(list(a), **kw)  # noqa: E731


def dataset_info(ref):
    d = Path(tempfile.mkdtemp())
    k("datasets", "metadata", ref, "-p", str(d))
    m = json.loads((d / "dataset-metadata.json").read_text())
    m = json.loads(m) if isinstance(m, str) else m
    return m.get("info") or m


def publish():
    from p2d import ADAPTER_SHA
    me = ka.verify()
    src, ref = ROOT / "checkpoints/m01_epoch1", f"{me}/{DATASET}"
    assert sha(src / "adapter_model.safetensors") == ADAPTER_SHA, "adapter does not match the pinned SHA-256"
    meta = {"id": ref, "title": "BLP m01 epoch1", "licenses": [{"name": "other"}]}
    if "ready" not in k("datasets", "status", ref, check=False).lower():
        d = Path(tempfile.mkdtemp())
        for f in ("adapter_model.safetensors", "adapter_config.json", "README.md"):
            shutil.copy(src / f, d)
        shutil.copy(ROOT / "docs/phase2d/licences/LLAMA_3.2_COMMUNITY_LICENSE.txt", d)
        (d / "NOTICE.txt").write_text(NOTICE)
        (d / "dataset-metadata.json").write_text(json.dumps(meta))
        print(k("datasets", "create", "-p", str(d), "-q"))  # private unless --public is given
        shutil.rmtree(d)
        for _ in range(30):  # Kaggle processes the upload first
            if "ready" in k("datasets", "status", ref, check=False).lower():
                break
            time.sleep(6)
    info = dataset_info(ref)
    assert info.get("isPrivate") is True, f"dataset is not private: {info.get('isPrivate')}"
    print("dataset", ref, "private")
    push(notebook(), gpu=False)  # CPU: a set-up test, no quota


def notebook(quota=None, mode="pilot"):
    """the committed notebook; for a GPU run only QUOTA_BEFORE is filled in, and MODE for the full run"""
    nb = json.loads(NB.read_text())
    if quota is not None:
        c = next(c for c in nb["cells"] if c["cell_type"] == "code")
        src = "".join(c["source"])
        assert src.count("QUOTA_BEFORE = None") == 1 and 'MODE = "pilot"' in src
        c["source"] = src.replace("QUOTA_BEFORE = None", f"QUOTA_BEFORE = {quota}").replace('MODE = "pilot"', f'MODE = "{mode}"')
    return nb


def push(nb, gpu, timeout=1800):
    d, me = Path(tempfile.mkdtemp()), ka.ACCOUNT
    (d / NB.name).write_text(json.dumps(nb))
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{me}/{KERNEL}", "title": KERNEL.replace("-", " "), "code_file": NB.name, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": gpu, "enable_internet": True, "dataset_sources": [f"{me}/{DATASET}"]}))
    print(k("kernels", "push", "-p", str(d), "-t", str(timeout), *(["--accelerator", "NvidiaTeslaT4"] if gpu else [])))
    if gpu:
        time.sleep(60)  # until Kaggle reports the new run, the status is still that of the finished set-up test


def check_dataset(ref):
    """private, ready, and the model file has the size of the pinned one (the notebook itself checks its SHA-256)"""
    if "ready" not in k("datasets", "status", ref).lower() or dataset_info(ref).get("isPrivate") is not True:
        sys.exit(f"{ref} is not ready or not private")
    size = (ROOT / "checkpoints/m01_epoch1/adapter_model.safetensors").stat().st_size
    if not re.search(rf"adapter_model\.safetensors\s+{size}\s", k("datasets", "files", ref)):
        sys.exit(f"{ref}: the model file is missing or has another size")


def wait_for_slot(hours=60):
    """until the other project's rows are done or cancelled, no session is active and the quota reading has settled"""
    end, last = time.time() + hours * 3600, None
    while time.time() < end:
        try:
            rows = json.loads(ka.SHARED.read_text())["runs"]
            held = [r["run"] for r in rows if r["project"] != "BLP" and r["state"] in ("waiting", "running")] or ka.active_sessions()
            used = None if held else ka.gpu_quota()[0]
        except (SystemExit, ValueError) as e:  # network or a half-written plan: try again
            held, used = [f"unreadable: {e}"], None
        now = f"held by {held}" if held else f"free, {used} h used"
        if now != last:
            print(dt.datetime.now(dt.timezone.utc).strftime("%F %TZ"), now, flush=True)
        if used is not None and now == last:
            return
        last = now
        time.sleep(300 if held else 90)
    sys.exit("the GPU slot was not released in time; nothing started")


def launch(go, mode="pilot"):
    """one run per mode; refuses while the previous run is not complete, if this one was already launched, or with too little quota"""
    ref = f"{ka.verify()}/{KERNEL}"
    used, rem, tot, refresh = ka.gpu_quota()
    print(f"{ref}: GPU {used} h used, {rem} h left of {tot} h (refresh {refresh})")
    ka.check_start(dt.datetime.now(dt.timezone.utc))
    led = ROOT / "experiments/gpu_ledger.jsonl"
    if any(json.loads(l)["kernel"] == f"{KERNEL}-{mode}" for l in led.read_text().splitlines()):
        sys.exit(f"the {mode} run has already been launched; a rerun needs its own approval")
    if rem < NEED[mode]:
        sys.exit(f"at least {NEED[mode]} GPU-hours must be left")
    if "COMPLETE" not in k("kernels", "status", ref):
        sys.exit("publish first and wait for the CPU set-up test to complete")
    if busy := ka.active_sessions():
        sys.exit(f"another session is active or unreadable, so the charge could not be measured: {busy}")
    ka.shared(ROW[mode], need=NEED[mode])
    if mode == "full":
        check_dataset(f"{ka.ACCOUNT}/{DATASET}")
    if not go:
        return print("checks pass; nothing started (no --go)")
    with led.open("a") as f:  # written first: a failed push must not lead to a second, unnoticed run
        f.write(json.dumps({"project": "BLP", "account": ka.LEDGER_NAME, "kernel": f"{KERNEL}-{mode}", "authorized_by": go,
                            "quota_used_before_h": used, "gpu_h_charged": None}) + "\n")
    ka.shared(ROW[mode], state="running")
    push(notebook(rem, mode), gpu=True, timeout=TIMEOUT[mode])


def status():
    print(k("kernels", "status", f"{ka.ACCOUNT}/{KERNEL}", check=False).strip())


def watch(mode="pilot", hours=48):
    """wait (one light status call every 5 minutes) until the run has finished, then fetch it"""
    ref, end = f"{ka.ACCOUNT}/{KERNEL}", time.time() + hours * 3600
    while time.time() < end:
        st = k("kernels", "status", ref, check=False)
        if "COMPLETE" in st:
            return fetch(mode)
        if "ERROR" in st or "CANCEL" in st:
            d = out_dir(ref)
            print(k("kernels", "output", ref, "-p", str(d), "-o", check=False))  # keep whatever a failed run left behind
            ka.shared(ROW[mode], state="done", note="failed; read the quota for the charge")
            sys.exit(f"{ref} did not finish: {st.strip()}; partial output and log: {d}. No automatic retry")
        time.sleep(300)
    sys.exit("not finished yet")


def quota_after(rep):
    """an actual reading if there is one, else a cautious bound: T4 x2 charged at twice the wall time"""
    return rep["quota_after_h"] if rep.get("quota_after_h") is not None else round(rep["quota_before_h"] - 2 * rep["wall_s"] / 3600, 2)


def out_dir(ref):
    """a new folder per download, so that no earlier output is overwritten"""
    d = ROOT / "kaggle_out" / ref.replace("/", "__") / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    d.mkdir(parents=True)
    return d


def fetch(mode="pilot"):
    ref = f"{ka.ACCOUNT}/{KERNEL}"
    st = k("kernels", "status", ref)
    if "complete" not in st.lower():
        sys.exit(f"{ref}: {st.strip()}")
    d = out_dir(ref)
    k("kernels", "output", ref, "-p", str(d), "-o", "--file-pattern", r"^(p2d_(pilot|full)\.zip|run_report\.json)$")
    rep = json.loads((d / "run_report.json").read_text())
    if rep["setup_test_only"]:
        sys.exit(f"{ref}: set-up test only (no GPU was selected)")
    if rep["mode"] != mode:
        sys.exit(f"{ref}: Kaggle still serves the {rep['mode']} output, not the {mode} run")
    rem = ka.gpu_quota()[1]
    if rep.get("quota_after_h") is None and rem <= rep["quota_before_h"]:  # more left than before means the week has reset
        rep["quota_after_h"] = rem
    dest = ROOT / "results/phase2d/kaggle"
    dest.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(d / f"p2d_{rep['mode']}.zip").extractall(dest)
    log = next(d.glob("*.log"))
    run = dest / f"p2d_{rep['mode']}"
    (run / "run_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    (run / "SHA256SUMS").write_text("".join(f"{sha(f)}  {f.name}\n" for f in sorted(d.iterdir()) if f.is_file()))  # raw downloads
    print("downloaded", ref, "->", run, "| log:", log)
    ka.shared(ROW[mode], state="done", charged_h=round(rep["quota_before_h"] - quota_after(rep), 2))
    if mode == "pilot":
        from p2d_pilot_check import check
        r = check(run, log, rep["quota_before_h"], quota_after(rep))
        r["measured"]["quota_after_is"] = "actual reading" if rep.get("quota_after_h") is not None else "upper-bound estimate (2 x wall time)"
        (run / "pilot_check.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["publish", "launch", "status", "fetch", "watch"]), a.add_argument("--go", default="")
    a.add_argument("--mode", choices=list(ROW), default="pilot"), a.add_argument("--wait", action="store_true")
    a = a.parse_args()
    if a.wait:
        wait_for_slot()
    {"publish": publish, "status": status, "fetch": lambda: fetch(a.mode), "watch": lambda: watch(a.mode), "launch": lambda: launch(a.go, a.mode)}[a.cmd]()
