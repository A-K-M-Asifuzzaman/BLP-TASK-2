"""Phase 2B: retrieval-augmented LoRA (TituLM-3B), DDP over both T4s. Training only; answers are generated on the Mac.

MODE=pilot  25 optimizer steps of the full configuration: peak memory, seconds per step, the first (longest) batch.
            micro-batch 4 is tried first; on OOM it falls back to micro-batch 2 x accumulation 8 (same effective batch).
MODE=full   one epoch with STYLE / BS / ACCUM fixed from the pilot; budget guard saves a resumable partial checkpoint.
Locally on CPU:  MODE=pilot P2B_TEST=1 TINY=<tiny llama dir> PROJ=. OUT=/tmp/o python notebooks/kaggle/p2b.py
"""
import datetime, hashlib, json, os, subprocess, sys, time
T0 = time.time()
TEST = os.environ.get("P2B_TEST")
P = os.environ.get("PROJ", "/tmp/proj")
W = os.environ.get("OUT", "/kaggle/working")
MODE, STYLE = os.environ.get("MODE", "pilot"), os.environ.get("STYLE", "rag3")
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
NPROC = "1" if TEST else "2"

if "LOCAL_RANK" not in os.environ:  # kernel entry: setup, contexts, then torchrun
    if not TEST:
        setup()  # noqa: F821
    r = subprocess.run([sys.executable, f"{P}/scripts/build_rag.py", "--from-config"], capture_output=True, text=True, check=True)
    got = json.loads(r.stdout.strip().splitlines()[-1])["train"]
    print("train contexts sha256", got, flush=True)
    assert got == os.environ.get("TRAIN_SHA", got), "train contexts differ from the audited local build"
    mon = None if TEST else subprocess.Popen("nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -l 30 >> "
                                             f"{W}/gpu_usage.csv", shell=True)
    tries = [("4", "4"), ("2", "8")] if MODE == "pilot" else [(os.environ["BS"], os.environ["ACCUM"])]
    for bs, acc in tries:
        env = {**os.environ, "BS": bs, "ACCUM": acc}
        r = subprocess.run(["torchrun", "--nproc_per_node", NPROC, f"{P}/notebooks/kaggle/p2b.py"], env=env,
                           timeout=int(os.environ.get("BUDGET_S", 50 * 60)))
        print(f"torchrun bs={bs} accum={acc} exit {r.returncode}, total s {time.time() - T0:.0f}", flush=True)
        if r.returncode == 0:
            break
    if mon:
        mon.kill()
    sys.exit()

import torch
import torch.distributed as dist
sys.path.insert(0, f"{P}/src")
import lm
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
if lm.DEV == "cuda":
    torch.cuda.set_device(rank)
dist.init_process_group("nccl" if lm.DEV == "cuda" else "gloo", timeout=datetime.timedelta(minutes=60))
D = f"{P}/data/rag"
out = f"{W}/p2b_{MODE}_{STYLE}_bs{os.environ['BS']}"
args = ["train", "--out", out, "--train-file", f"{D}/train.jsonl", "--dev-file", "",
        "--style", STYLE, "--epochs", "1", "--bs", os.environ["BS"], "--accum", os.environ["ACCUM"], "--max-len", "384",
        "--stop-at", str(T0 + float(os.environ.get("TRAIN_S", 45 * 60)))]
if MODE == "pilot":
    args += ["--max-steps", "25"]
if TEST:
    args += ["--model", os.environ["TINY"], "--revision", "main", "--max-steps", "3"]
sys.argv = ["lm.py", *args]
m, tok = lm.main()
chk = torch.tensor([sum(float(p.double().sum()) for n, p in m.named_parameters() if "lora_" in n)], device=lm.DEV)
allc = [torch.zeros_like(chk) for _ in range(world)]
dist.all_gather(allc, chk)
assert all(torch.allclose(c, allc[0]) for c in allc), f"ranks diverged: {allc}"
if rank == 0:
    print(f"[{time.time() - T0:.0f}s] LoRA weights identical on all ranks: {float(chk):.4f}", flush=True)
    subprocess.run(f"rm -f {out}/*/state.pt" if MODE == "pilot" else "true", shell=True)
    for f in sorted(os.popen(f"ls {out}/*/adapter_model.safetensors 2>/dev/null").read().split()):
        print("sha256", f, hashlib.sha256(open(f, "rb").read()).hexdigest(), flush=True)
dist.destroy_process_group()
