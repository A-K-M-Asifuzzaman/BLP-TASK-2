"""Bundle src/*.py into one private Kaggle script kernel and push it.

    python scripts/push_kernel.py notebooks/kaggle/probe.py --timeout 1100 [--dry]
Data is cloned in the kernel from the pinned official repo; nothing private is uploaded.
"""
import argparse
import base64
import json
import subprocess
import tempfile
from pathlib import Path

import kaggle_account

ROOT = Path(__file__).resolve().parents[1]
SETUP = '''
import base64, json, os, subprocess, sys, pathlib
_FILES = json.loads({files!r})
def setup():
    p = pathlib.Path("/tmp/proj")
    for n, c in _FILES.items():
        (p / n).parent.mkdir(parents=True, exist_ok=True); (p / n).write_bytes(base64.b64decode(c))
    sh = lambda c: subprocess.run(c, shell=True, check=True)
    sh("pip install -q bert-score==0.3.13 rouge-score==0.1.2 sacrebleu==2.6.0 'git+https://github.com/csebuetnlp/normalizer@d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9' 2>&1 | tail -3")
    sh("git clone -q https://github.com/AridHasan/blp27_task2 /tmp/proj/external/blp27_task2 && git -C /tmp/proj/external/blp27_task2 checkout -q de491fe8c00a0e41eaad208e9d39a6c39b483f6f")
    sh(sys.executable + " /tmp/proj/scripts/prepare_data.py")
    sh("pip uninstall -y -q torchao")  # image ships 0.10, peft refuses to load beside it; unused here
    sh("pip freeze > /kaggle/working/pip_freeze.txt")
'''
a = argparse.ArgumentParser()
a.add_argument("script"), a.add_argument("--timeout", default="1100"), a.add_argument("--dry", action="store_true")
a.add_argument("--accelerator", default="NvidiaTeslaT4"), a.add_argument("--kernel-source", action="append", default=[])
a.add_argument("--account", required=True, choices=["primary"], help="the owner's own account; collaborators launch their own runs")
a.add_argument("--project", required=True, choices=["BLP"], help="ledger project; other projects use their own repos")
a.add_argument("--authorized-by", required=True, help="the approval this GPU run is charged against, e.g. 'Phase 2B 2.0 GPU-h'")
a.add_argument("--slug", help="kernel slug suffix (default: script name)"), a.add_argument("--env", action="append", default=[],
               help="K=V set in os.environ before the script runs")
a = a.parse_args()
files = {str(f.relative_to(ROOT)): base64.b64encode(f.read_bytes()).decode()
         for f in [*ROOT.glob("src/*.py"), ROOT / "scripts/prepare_data.py", ROOT / "configs/data_manifest.json",
                   ROOT / "scripts/build_rag.py", ROOT / "scripts/audit_data.py", ROOT / "configs/rag_train_ctx.json.gz",
                   (ROOT / a.script).resolve()]
         if not f.name.startswith("._")}
slug = "blp27-2a-bn-" + (a.slug or Path(a.script).stem.replace("_", "-"))
user = kaggle_account.verify(a.account)
used, rem, tot, ref = kaggle_account.gpu_quota(a.account)
print(f"account {a.account} = {user}: GPU {used} h used, {rem} h remaining of {tot} h (refresh {ref})")
d = Path(tempfile.mkdtemp())
env = "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in (e.split("=", 1) for e in a.env))
code = SETUP.replace("{files!r}", repr(json.dumps(files))) + env + Path(a.script).read_text()
(d / "main.py").write_text(code)
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{user}/{slug}", "title": slug, "code_file": "main.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [],
    "competition_sources": [], "kernel_sources": a.kernel_source}))
compile(code, "main.py", "exec")
print(d)
if not a.dry:
    print(kaggle_account.run(a.account, ["kernels", "push", "-p", str(d), "-t", a.timeout, "--accelerator", a.accelerator]))
    with open(ROOT / "experiments/gpu_ledger.jsonl", "a") as f:  # before-quota only; fill gpu_h_charged after the run
        f.write(json.dumps({"project": a.project, "account": a.account, "kernel": slug, "authorized_by": a.authorized_by,
                            "quota_used_before_h": used, "gpu_h_charged": None}) + "\n")
