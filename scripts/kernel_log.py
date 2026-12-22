"""Download a finished kernel's outputs and print its log without HTTP/progress noise.

    python scripts/kernel_log.py <slug> --account primary|secondary
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import kaggle_account

NOISE = re.compile(r"HTTP Request|it/s|B/s|s/it|%\||HF_TOKEN|UNEXPECTED|frozen|^\s*$")
slug = sys.argv[1]
assert "--account" in sys.argv, "name the Kaggle account: --account <alias>"
alias = sys.argv[sys.argv.index("--account") + 1]
user = kaggle_account.verify(alias)
d = Path(__file__).resolve().parents[1] / "kaggle_out" / slug
d.mkdir(parents=True, exist_ok=True)
r = subprocess.run([kaggle_account.CLI, "kernels", "output", f"{user}/{slug}", "-p", str(d), "-o"], env=kaggle_account.env(alias), capture_output=True, text=True)
log = d / f"{slug}.log"
if r.returncode or not log.exists():
    sys.exit(f"download failed:\n{r.stdout}\n{r.stderr}")
txt = "".join(e["data"] for e in json.loads(log.read_text()))
(d / "log.txt").write_text(txt)
print("\n".join(l for l in txt.splitlines() if not NOISE.search(l)))
