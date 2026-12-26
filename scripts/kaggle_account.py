"""The authorized Kaggle account for this project. No credential is ever stored in the repo or printed.

Every call first asks the CLI who is signed in and stops unless it is ACCOUNT; signed out also stops. There is no
switching and no fallback (docs/KAGGLE_ACCOUNTS.md).

    python scripts/kaggle_account.py check     # read-only: authenticated username + GPU quota
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CONFIG = Path.home() / ".config/kaggle-accounts/accounts.json"  # {"primary": {"username": ...}}; no credential, not in this public repo
ACCOUNT = json.loads(CONFIG.read_text())["primary"]["username"] if CONFIG.exists() else None  # None: every call stops
LEDGER_NAME = "execution-2026-12-23"  # what the public ledger calls ACCOUNT
SHARED = CONFIG.with_name("gpu_allocation.json")
NOT_BEFORE = dt.datetime(2026, 12, 26, tzinfo=dt.timezone.utc)  # earliest approved GPU start
POLICY_CLEARED = True  # 2026-12-26: the owner closed the earlier account; one active account remains (docs/KAGGLE_ACCOUNTS.md)
CLI = os.environ.get("KAGGLE_CLI", str(Path.home() / ".pyenv/versions/3.12.6/bin/kaggle"))  # real binary: pyenv shims need HOME
SECRET = re.compile(r"key|token|secret|password", re.I)


def env():
    """inherited Kaggle settings are ignored"""
    return {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")} | {"KAGGLE_CONFIG_DIR": tempfile.mkdtemp()}


def cli(args):
    return subprocess.run([CLI, *args], env=env(), capture_output=True, text=True)


def verify():
    """stops unless the signed-in user is ACCOUNT; returns the username"""
    m = re.search(r"username: (\S+)", cli(["config", "view"]).stdout)
    if not ACCOUNT or (got := m and m.group(1)) != ACCOUNT:
        raise SystemExit(f"stopped: Kaggle is signed in as {m and m.group(1)}, only {ACCOUNT} is authorized")
    return got


def run(args, check=True):
    """the kaggle CLI, after the account check; output lines that mention keys or tokens are dropped"""
    verify()
    r = cli(args)
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if not SECRET.search(l) and "outdated `kaggle`" not in l)
    if check and r.returncode:
        raise SystemExit(f"kaggle {args[0]} failed:\n{out}")
    return out


def check_start(now):
    if not POLICY_CLEARED:
        raise SystemExit("no GPU run: Kaggle's account-policy requirements are not recorded as resolved (docs/KAGGLE_ACCOUNTS.md)")
    if now < NOT_BEFORE:
        raise SystemExit(f"no GPU run before {NOT_BEFORE:%d %b %Y %H:%M} UTC (docs/KAGGLE_ACCOUNTS.md)")


def gpu_quota():
    """(used h, remaining h, total h, refresh) from `kaggle quota`; authentication is exercised by this call"""
    for l in run(["quota"]).splitlines():
        if l.startswith("GPU"):
            _, used, rem, tot, ref = l.split()
            return float(used.rstrip("h")), float(rem.rstrip("h")), float(tot.rstrip("h")), ref
    raise SystemExit("no GPU quota line")


def active_sessions():
    """kernels of the account that are queued or running, or whose state cannot be read; a session lasts at most 12 h, so the latest runs suffice"""
    refs = re.findall(rf"^({re.escape(ACCOUNT)}/[\w-]+)\s", run(["kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", "10"]), re.M)
    if not refs:
        raise SystemExit("could not list the account's kernels")
    return [r for r in refs if not re.search("COMPLETE|ERROR|CANCEL", run(["kernels", "status", r], check=False))]


def shared(name, need=None, **change):
    """the plan shared with the other project on this quota (docs/KAGGLE_ACCOUNTS.md). With `need`, stops unless the
    remaining hours cover it on top of everything the other project has reserved; `change` updates our own row."""
    if not SHARED.exists():
        raise SystemExit("no GPU run: the shared GPU plan is missing (docs/KAGGLE_ACCOUNTS.md)")
    d = json.loads(SHARED.read_text())
    row = next(r for r in d["runs"] if (r["project"], r["run"]) == ("BLP", name))
    if need is not None:
        other = [r for r in d["runs"] if r["project"] != "BLP" and r["state"] in ("waiting", "running")]
        if any(r["state"] == "running" for r in other):
            raise SystemExit("no GPU run: the other project's session is marked as running")
        if (left := gpu_quota()[1]) - sum(r["cap_h"] for r in other) < need:
            raise SystemExit(f"no GPU run: {left} h left do not cover {need} h plus the other project's reservation")
    if change:
        row.update(change)
        SHARED.write_text(json.dumps(d, indent=1) + "\n")


if __name__ == "__main__":
    assert sys.argv[1:] == ["check"]
    user = verify()
    used, rem, tot, ref = gpu_quota()
    print(json.dumps({"username": user, "authenticated": True,
                      "gpu_used_h": used, "gpu_remaining_h": rem, "gpu_total_h": tot, "refresh": ref}))
