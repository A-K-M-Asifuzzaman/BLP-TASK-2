"""M01: TituLM-3B LoRA, 1 epoch, DDP over both T4s, then each GPU answers half of dev and dev-test.
Locally testable on CPU:  M01_TEST=1 torchrun --nproc_per_node 2 notebooks/kaggle/m01.py
"""
import datetime, json, os, subprocess, sys, time
T0 = time.time()
TEST = os.environ.get("M01_TEST")
P = os.environ.get("PROJ", "/tmp/proj")
W = os.environ.get("OUT", "/kaggle/working")
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

if "LOCAL_RANK" not in os.environ:  # kernel entry: setup, then hand over to torchrun
    setup()  # noqa: F821
    mon = subprocess.Popen("nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -l 60 >> "
                           f"{W}/gpu_usage.csv", shell=True)
    r = subprocess.run(["torchrun", "--nproc_per_node", "2", f"{P}/notebooks/kaggle/m01.py"], timeout=int(os.environ.get("BUDGET_S", 26 * 60)))
    mon.kill()
    print("torchrun exit", r.returncode, "total s", round(time.time() - T0), flush=True)
    sys.exit()

import torch
import torch.distributed as dist
sys.path.insert(0, f"{P}/src")
import lm
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
if lm.DEV == "cuda":
    torch.cuda.set_device(rank)
dist.init_process_group("nccl" if lm.DEV == "cuda" else "gloo", timeout=datetime.timedelta(minutes=60))


def say(*a):
    print(f"[{time.time() - T0:.0f}s r{rank}]", *a, flush=True)


D = f"{P}/data"
out = f"{W}/m01_titulm_lora"
args = ["train", "--out", out, "--train-file", f"{D}/train.jsonl", "--dev-file", f"{D}/dev.jsonl", "--epochs", "1",
        "--bs", "4", "--accum", "4", "--max-len", "224", "--stop-at", str(T0 + float(os.environ.get("TRAIN_S", 15 * 60)))]
if TEST:
    args += ["--model", os.environ["TINY"], "--revision", "main", "--max-steps", "3", "--bs", "2", "--accum", "2"]
sys.argv = ["lm.py", *args]  # lm.main() parses the CLI and returns train()'s (model, tokenizer)
m, tok = lm.main()
chk = torch.tensor([sum(float(p.double().sum()) for n, p in m.named_parameters() if "lora_" in n)], device=lm.DEV)
allc = [torch.zeros_like(chk) for _ in range(world)]
dist.all_gather(allc, chk)
assert all(torch.allclose(c, allc[0]) for c in allc), f"ranks diverged: {allc}"
say("training done; LoRA weights identical on all ranks", float(chk))
m = m.merge_and_unload()
for name in ("dev", "dev_test"):
    rows = lm.read(f"{D}/{name}.jsonl")
    if TEST:
        rows = rows[:10]
    mine = rows[rank::world]
    t = time.time()
    g = lm.generate(m, tok, mine, bs=96, max_new=160, do_sample=False)
    json.dump({k: v[0] for k, v in g.items()}, open(f"{W}/shard_{name}_{rank}.json", "w"), ensure_ascii=False)
    say(name, len(mine), "answers, gen s", round(time.time() - t))
dist.barrier()
if rank == 0:
    for name in ("dev", "dev_test"):
        rows = lm.read(f"{D}/{name}.jsonl")[:10 if TEST else None]
        ans = {}
        for r in range(world):
            ans.update(json.load(open(f"{W}/shard_{name}_{r}.json")))
        assert set(ans) == {r["id"] for r in rows}, "shard merge lost ids"
        lm.write_task(f"{W}/{name}_m01.jsonl", rows, ans, "titulm-3b-lora-2A-bn")
        for r in rows[:5]:
            say("SAMPLE", name, r["question"], "=>", ans[r["id"]][:200])
    subprocess.run(f"rm -f {out}/*/state.pt {W}/shard_*.json", shell=True)
    say("all written")
dist.destroy_process_group()
