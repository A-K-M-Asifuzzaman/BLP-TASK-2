"""Explicit, isolated Kaggle accounts. No credential is ever stored in the repo or printed.

Account registry, outside the repo (directory 0700, files 0600):
  ~/.config/kaggle-accounts/accounts.json   {"primary": {"username": "..."}, "secondary": {"username": "..."}}
  ~/.config/kaggle-accounts/<alias>/kaggle.json   that account's legacy API key (not needed for primary)

primary   = the CLI's normal login (~/.kaggle/access_token).
other     = the CLI runs with HOME and KAGGLE_CONFIG_DIR set to the account's own directory, so the primary's
            ~/.kaggle/access_token (which the CLI always tries first) is invisible to it.
Every call names its account; the authenticated username is checked against the registry before anything is pushed.

    python scripts/kaggle_account.py check secondary     # read-only: authenticated username + GPU quota
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REG = Path.home() / ".config/kaggle-accounts"
CLI = os.environ.get("KAGGLE_CLI", "/Users/asifzaman/.pyenv/versions/3.12.6/bin/kaggle")  # real binary: pyenv shims need HOME
SECRET = re.compile(r"key|token|secret|password", re.I)


def accounts():
    return json.loads((REG / "accounts.json").read_text())


def env(alias):
    if alias not in accounts():
        raise SystemExit(f"unknown Kaggle account alias {alias!r}; known: {sorted(accounts())}")
    e = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")}  # no inherited token or config dir
    if alias != "primary":
        d = REG / alias
        if (d / ".kaggle").exists():
            raise SystemExit(f"{d}/.kaggle must not exist (it would shadow the isolated key)")
        e |= {"HOME": str(d), "KAGGLE_CONFIG_DIR": str(d)}
    return e


def run(alias, args, check=True):
    """kaggle CLI as `alias`; output lines that mention keys or tokens are dropped."""
    r = subprocess.run([CLI, *args], env=env(alias), capture_output=True, text=True)
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if not SECRET.search(l) and "outdated `kaggle`" not in l)
    if check and r.returncode:
        raise SystemExit(f"kaggle {args[0]} failed for account {alias!r}:\n{out}")
    return out


def whoami(alias):
    m = re.search(r"username: (\S+)", run(alias, ["config", "view"]))
    return m.group(1) if m else None


def verify(alias):
    """the authenticated user must be the registered one; returns the username"""
    want, got = accounts()[alias]["username"], whoami(alias)
    if got != want:
        raise SystemExit(f"account {alias!r}: authenticated as {got!r}, expected {want!r}. Refusing to continue.")
    return got


def gpu_quota(alias):
    """(used h, remaining h, total h, refresh) from `kaggle quota`; authentication is exercised by this call"""
    for l in run(alias, ["quota"]).splitlines():
        if l.startswith("GPU"):
            _, used, rem, tot, ref = l.split()
            return float(used.rstrip("h")), float(rem.rstrip("h")), float(tot.rstrip("h")), ref
    raise SystemExit(f"no GPU quota line for account {alias!r}")


if __name__ == "__main__":
    cmd, alias = sys.argv[1], sys.argv[2]
    assert cmd == "check"
    user = verify(alias)
    used, rem, tot, ref = gpu_quota(alias)
    print(json.dumps({"alias": alias, "username": user, "authenticated": True,
                      "gpu_used_h": used, "gpu_remaining_h": rem, "gpu_total_h": tot, "refresh": ref}))
