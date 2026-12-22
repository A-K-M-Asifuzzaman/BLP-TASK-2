"""Phase 2D without file transfers: private Kaggle dataset + notebook on the owner's account, results read back from the
collaborator's shared copy. Uses the owner's own login only (scripts/kaggle_account.py). Never starts a GPU run.

    python scripts/p2d_remote.py publish            # private model dataset (shared read-only) + private notebook, CPU set-up test
    python scripts/p2d_remote.py status             # state of the owner's set-up test and of any shared copy
    python scripts/p2d_remote.py fetch [--kernel user/slug]   # download a finished copy, run the six pilot checks
    python scripts/p2d_remote.py watch              # the same, but waits for the copy to finish first
The collaborator's username comes from the account registry outside the repo; it is not a credential.
"""
import argparse
import csv
import io
import json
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
NB = ROOT / "notebooks/kaggle/p2d_collaborator.ipynb"
k = lambda *a, **kw: ka.run("primary", list(a), **kw)  # noqa: E731


def dataset_info(ref):
    d = Path(tempfile.mkdtemp())
    k("datasets", "metadata", ref, "-p", str(d))
    m = json.loads((d / "dataset-metadata.json").read_text())
    m = json.loads(m) if isinstance(m, str) else m
    return m.get("info") or m


def publish():
    from p2d import ADAPTER_SHA
    me, friend = ka.verify("primary"), ka.accounts()["secondary"]["username"]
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
    want = [{"username": friend, "role": "reader"}]
    if [c.get("username") for c in info.get("collaborators") or []] != [friend]:
        d = Path(tempfile.mkdtemp())
        # isPrivate must be sent: the CLI treats a missing value as "make public"
        (d / "dataset-metadata.json").write_text(json.dumps(meta | {"isPrivate": True, "collaborators": want, "description": NOTICE}))
        k("datasets", "metadata", ref, "--update", "-p", str(d))
        info = dataset_info(ref)
    assert info.get("isPrivate") is True, "dataset must stay private"
    print("dataset", ref, "private; shared with:", info.get("collaborators"))
    d = Path(tempfile.mkdtemp())
    shutil.copy(NB, d)
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{me}/{KERNEL}", "title": KERNEL.replace("-", " "), "code_file": NB.name, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_internet": True, "dataset_sources": [ref]}))  # CPU: a set-up test, no quota
    print(k("kernels", "push", "-p", str(d), "-t", "1800"))


def copies():
    """the collaborator's copies of the notebook that are shared with the owner, newest first"""
    me, friend = ka.verify("primary"), ka.accounts()["secondary"]["username"]
    refs = []
    for how in (["--parent", f"{me}/{KERNEL}"], ["--user", friend, "-s", "blp phase 2d"]):
        lines = [l for l in k("kernels", "list", *how, "--sort-by", "dateRun", "-v", check=False).splitlines() if "," in l]
        start = next((n for n, l in enumerate(lines) if l.startswith("ref,")), len(lines))
        refs += [r["ref"] for r in csv.DictReader(io.StringIO("\n".join(lines[start:]))) if (r["ref"] or "").startswith(friend + "/")]
    if not refs and "has status" in k("kernels", "status", f"{friend}/{KERNEL}", check=False):  # listings may omit shared private copies
        refs = [f"{friend}/{KERNEL}"]
    return list(dict.fromkeys(refs))


def status():
    me = ka.verify("primary")
    for ref in [f"{me}/{KERNEL}", *copies()]:
        print(ref, "|", k("kernels", "status", ref, check=False).strip())


def watch(ref=None, hours=12):
    """wait (one light status call every 5 minutes) until a shared copy has finished, then fetch it"""
    end = time.time() + hours * 3600
    while time.time() < end:
        found = [ref] if ref else copies()
        st = k("kernels", "status", found[0], check=False) if found else ""
        if "COMPLETE" in st:
            return fetch(found[0])
        if "ERROR" in st or "CANCEL" in st:
            sys.exit(f"{found[0]} did not finish: {st.strip()}")
        time.sleep(300)
    sys.exit("no finished copy yet")


def quota_after(rep):
    """an actual reading if there is one, else a cautious bound: T4 x2 charged at twice the wall time"""
    return rep["quota_after_h"] if rep.get("quota_after_h") is not None else round(rep["quota_before_h"] - 2 * rep["wall_s"] / 3600, 2)


def fetch(ref=None):
    found = [ref] if ref else copies()
    if not found:
        sys.exit("no shared copy is visible yet")
    ref = found[0]
    st = k("kernels", "status", ref)
    if "complete" not in st.lower():
        sys.exit(f"{ref}: {st.strip()}")
    d = ROOT / "kaggle_out" / ref.replace("/", "__")
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    k("kernels", "output", ref, "-p", str(d), "-o", "--file-pattern", r"^(p2d_(pilot|full)\.zip|run_report\.json)$")
    rep = json.loads((d / "run_report.json").read_text())
    if rep["setup_test_only"]:
        sys.exit(f"{ref}: set-up test only (no GPU was selected)")
    dest = ROOT / "results/phase2d/kaggle"
    dest.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(d / f"p2d_{rep['mode']}.zip").extractall(dest)
    log = next(d.glob("*.log"))
    run = dest / f"p2d_{rep['mode']}"
    (run / "run_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print("downloaded", ref, "->", run, "| log:", log)
    if rep["mode"] == "pilot":
        from p2d_pilot_check import check
        r = check(run, log, rep["quota_before_h"], quota_after(rep))
        r["measured"]["quota_after_is"] = "read by the collaborator" if rep.get("quota_after_h") is not None else "upper-bound estimate (2 x wall time)"
        (run / "pilot_check.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["publish", "status", "fetch", "watch"]), a.add_argument("--kernel")
    a = a.parse_args()
    {"publish": publish, "status": status, "fetch": lambda: fetch(a.kernel), "watch": lambda: watch(a.kernel)}[a.cmd]()
