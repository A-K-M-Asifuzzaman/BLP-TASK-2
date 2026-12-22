"""MAIN RUN. Two T4s in one session (quota is charged per session, not per GPU).
  GPU0  TituLM-3B LoRA: 2 epochs -> greedy dev answers per epoch -> official dev BERTScore picks the epoch
        -> dev-test answers from that epoch only (dev-test is NOT scored here)
  GPU1  official mT5 baseline script, 1 of 5 epochs (budget), then beam-4 answers for dev and dev-test
"""
import gc, json, os, random, runpy, subprocess, sys, time
T0 = time.time()
ROLE = os.environ.get("ROLE")
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
W = "/kaggle/working"
DEADLINE = T0 + float(os.environ.get("BUDGET_S", 88 * 60))


def say(*a):
    print(f"[{time.time() - T0:.0f}s {ROLE}]", *a, flush=True)


if not ROLE:
    setup()  # noqa: F821
    ps = [subprocess.Popen([sys.executable, "/tmp/proj/notebooks/kaggle/main.py"],
                           env={**os.environ, "ROLE": r, "CUDA_VISIBLE_DEVICES": g, "BUDGET_S": str(DEADLINE - time.time())})
          for r, g in (("lm", "0"), ("mt5", "1"))]
    mon = subprocess.Popen("nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -l 60 >> "
                           f"{W}/gpu_usage.csv", shell=True)
    for p in ps:
        try:
            p.wait(max(1, DEADLINE + 60 - time.time()))
        except subprocess.TimeoutExpired:
            p.kill(); print("KILLED at deadline", flush=True)
    mon.kill()
    sys.exit()

sys.path.insert(0, "/tmp/proj/src")
import torch
import lm
D = "/tmp/proj/data"
dev, devtest = lm.read(f"{D}/dev.jsonl"), lm.read(f"{D}/dev_test.jsonl")


def official_f1(rows, answers):
    import evaluate as ev
    P, R, F = ev.bertscore([answers[r["id"]] for r in rows], [r["answer"] for r in rows], "cuda")
    ev._SCORER.clear(); gc.collect(); torch.cuda.empty_cache()
    return sum(F) / len(F)


if ROLE == "lm":
    out = f"{W}/titulm_lora"
    for bs, acc in ((8, 4), (4, 8)):  # same effective batch; second only if the first OOMs
        try:
            sys.argv = ["lm.py", "train", "--out", out, "--train-file", f"{D}/train.jsonl", "--dev-file", f"{D}/dev.jsonl",
                        "--bs", str(bs), "--accum", str(acc), "--stop-at", str(DEADLINE - 28 * 60)]
            lm.main(); break
        except torch.OutOfMemoryError as e:
            say("OOM, retrying smaller micro-batch", str(e)[:150]); gc.collect(); torch.cuda.empty_cache()
            subprocess.run(f"rm -rf {out}", shell=True)
    from peft import PeftModel
    tok, base = lm.load(lm.MODEL, lm.REVISION)
    sel = {}
    for ep in sorted(os.listdir(out)):
        if not ep.startswith("epoch"): continue
        m = PeftModel.from_pretrained(base, f"{out}/{ep}")
        t = time.time(); g = lm.generate(m, tok, dev, do_sample=False)
        ans = {k: v[0] for k, v in g.items()}
        lm.write_task(f"{W}/dev_titulm_{ep}.jsonl", dev, ans, "titulm-3b-lora-2A-bn")
        sel[ep] = official_f1(dev, ans)
        say(ep, "dev BERTScore F1", round(sel[ep], 4), "gen s", round(time.time() - t))
        for r in dev[:6]: say("SAMPLE", ep, r["question"], "=>", ans[r["id"]][:250])
        base = m.unload()
        if time.time() > DEADLINE - 15 * 60: say("time: stop evaluating epochs"); break
    best = max(sel, key=sel.get)
    json.dump({"dev_f1_by_epoch": sel, "selected": best}, open(f"{W}/titulm_selection.json", "w"))
    m = PeftModel.from_pretrained(base, f"{out}/{best}").merge_and_unload()
    t = time.time(); g = lm.generate(m, tok, devtest, do_sample=False)
    lm.write_task(f"{W}/devtest_titulm_{best}.jsonl", devtest, {k: v[0] for k, v in g.items()}, "titulm-3b-lora-2A-bn")
    say("dev-test answers written (not scored)", best, "gen s", round(time.time() - t))
    subprocess.run(f"rm -f {out}/*/state.pt", shell=True)  # optimizer state is 2x adapter size; resumption no longer needed

if ROLE == "mt5":
    O = "/tmp/proj/external/blp27_task2"
    tiny = "/tmp/tiny.jsonl"
    with open(tiny, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in dev[:8])
    torch.cuda.is_bf16_supported = lambda *a, **k: False  # T4 has no native bf16: run the recipe in fp32
    os.chdir(O)
    sys.argv = ["mt5_baseline.py", "--subtasks", "2A", "--langs", "bn", "--epochs", "1", "--batch-size", "4",
                "--grad-accum", "8", "--max-target-length", "256", "--train-file", f"{D}/train.jsonl",
                "--dev-file", f"{D}/dev.jsonl", "--test-file", tiny, "--output-dir", "/tmp/mt5"]
    t = time.time()
    runpy.run_path(f"{O}/baselines/mt5_baseline.py", run_name="__main__")
    say("official mT5 script done s", round(time.time() - t))
    subprocess.run(f"cp /tmp/mt5/2A_bn/checkpoint-*/trainer_state.json {W}/mt5_trainer_state.json", shell=True)
    sys.path.insert(0, O)
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/tmp/mt5/2A_bn/best")
    m = AutoModelForSeq2SeqLM.from_pretrained("/tmp/mt5/2A_bn/best").cuda().eval()
    # identical decoding to the official script (beam 4, no_repeat_ngram_size 3, max 512 new tokens) at a larger batch
    for name, rows in (("dev", dev), ("devtest", devtest)):
        t, ans = time.time(), {}
        order = sorted(rows, key=lambda r: -len(r["question"]))
        for i in range(0, len(order), 32):
            b = order[i:i + 32]
            enc = tok([f"Answer in Bangla: {r['question']}" for r in b], max_length=256, truncation=True, padding=True,
                      return_tensors="pt").to("cuda")
            with torch.no_grad():
                g = m.generate(**enc, max_new_tokens=512, num_beams=4, no_repeat_ngram_size=3)
            for r, a in zip(b, tok.batch_decode(g, skip_special_tokens=True)):
                ans[r["id"]] = a.strip()
            if time.time() > DEADLINE - 120: say("DEADLINE in mT5 generation", name, len(ans)); break
        lm.write_task(f"{W}/{name}_mt5_1ep.jsonl", rows, ans, "mt5-base-2A-bn") if len(ans) == len(rows) else None
        say("mT5", name, len(ans), "gen s", round(time.time() - t))
say("done")
