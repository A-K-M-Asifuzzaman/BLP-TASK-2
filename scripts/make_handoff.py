"""Build the collaborator's pilot package in handoff/ (gitignored: it holds model weights). Never uploads anything.

    python scripts/make_handoff.py [--force]
Refuses to replace an existing bundle without --force: a rebuild changes its checksum (docs/phase2d/KAGGLE_RUNBOOK.md).
Stops unless the adapter matches the pinned SHA-256, the notebook is in pilot mode and its pinned commit is on GitHub.
"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks/kaggle"))
from p2d import ADAPTER_SHA  # noqa: E402

NOTICE = """Built with Llama

Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved.

This folder holds a LoRA adapter for hishab/titulm-llama-3.2-3b-v2.0 (a Llama 3.2 derivative), trained on the Bangla
training split of MultiNativQA (CC BY-NC-SA 4.0). For private, non-commercial research use in BLP-2027 Task 2 only.
"""
REPORT = """BLP Phase 2D - PILOT run report (please fill in)

Exposed Kaggle API key cancelled (write "done" and the date, or "not applicable"; never write the key):
GPU quota left BEFORE the run (hours):
GPU quota left AFTER the run (hours):
Start time (with time zone):
End time:
Accelerator shown in the settings (should be GPU T4 x2):
Status shown by Kaggle (Successful / Failed / Cancelled):
Did you change anything in the notebook? (should be no):
Anything unusual (please do not mention scores):
"""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    src, nb = ROOT / "checkpoints/m01_epoch1", ROOT / "notebooks/kaggle/p2d_collaborator.ipynb"
    assert sha(src / "adapter_model.safetensors") == ADAPTER_SHA, "adapter does not match the pinned SHA-256"
    code = "".join("".join(c["source"]) for c in json.loads(nb.read_text())["cells"] if c["cell_type"] == "code")
    commit = re.search(r'COMMIT = "([0-9a-f]{40})"', code).group(1)
    assert 'MODE = "pilot"' in code, "notebook is not in pilot mode"
    on = subprocess.run(["git", "-C", str(ROOT), "branch", "-r", "--contains", commit], capture_output=True, text=True).stdout
    assert "origin/" in on, "pinned commit is not on GitHub"
    out = ROOT / "handoff/phase2d_pilot"
    bundle = out.with_suffix(".zip")  # one file to send
    if bundle.exists() and "--force" not in sys.argv:
        sys.exit(f"{bundle} exists (sha256 {sha(bundle)}); use --force to replace it")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    with zipfile.ZipFile(out / "m01_epoch1.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("adapter_model.safetensors", "adapter_config.json", "README.md"):
            z.write(src / f, f"m01_epoch1/{f}")
        z.write(ROOT / "docs/phase2d/licences/LLAMA_3.2_COMMUNITY_LICENSE.txt", "m01_epoch1/LLAMA_3.2_COMMUNITY_LICENSE.txt")
        z.writestr("m01_epoch1/NOTICE.txt", NOTICE)
    shutil.copy(nb, out)
    shutil.copy(ROOT / "docs/phase2d/PILOT_START_HERE.md", out / "START_HERE.md")
    (out / "RUN_REPORT.txt").write_text(REPORT)
    files = sorted(f for f in out.iterdir())
    (out / "SHA256SUMS").write_text("".join(f"{sha(f)}  {f.name}\n" for f in files))
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(out.iterdir()):
            z.write(f, f"{out.name}/{f.name}")
    print("send this file:", bundle, "\nsha256", sha(bundle))
    print("code commit", commit, "\nadapter sha256", ADAPTER_SHA)
    print((out / "SHA256SUMS").read_text(), out)


if __name__ == "__main__":
    main()
