"""PROBE (hard cap ~15 min): hardware, scorer parity, mT5 precision/speed, candidate comparison, LoRA speed."""
import gc, json, os, random, subprocess, sys, time
T0 = time.time()
ROLE = os.environ.get("ROLE")
os.environ.setdefault("HF_HOME", "/tmp/hf")
OUT = "/kaggle/working"


def say(*a):
    print(f"[{time.time() - T0:.0f}s {ROLE}]", *a, flush=True)


if not ROLE:
    setup()  # noqa: F821  (prepended by scripts/push_kernel.py)
    print(subprocess.run("nvidia-smi; df -h /tmp /kaggle/working; free -g", shell=True, capture_output=True, text=True).stdout)
    ps = [subprocess.Popen([sys.executable, "/tmp/proj/notebooks/kaggle/probe.py"],
                           env={**os.environ, "ROLE": r, "CUDA_VISIBLE_DEVICES": g}) for r, g in (("models", "0"), ("speed", "1"))]
    end = time.time() + 14 * 60
    for p in ps:
        try:
            p.wait(max(1, end - time.time()))
        except subprocess.TimeoutExpired:
            p.kill(); print("KILLED at deadline", flush=True)
    sys.exit()

sys.path.insert(0, "/tmp/proj/src")
import torch
import lm
dev = lm.read("/tmp/proj/data/dev.jsonl")
random.seed(0)
S = random.sample(dev, 300)

if ROLE == "models":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cut = lambda r: " ".join(r["answer"].split()[:60])  # same text for every tokenizer, bounded memory
    words = sum(len(cut(r).split()) for r in S)
    ALL = [("hishab/titulm-llama-3.2-3b-v2.0", lm.REVISION, torch.float16),
                          ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", torch.float16),
                          ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37", torch.bfloat16),
                          ("unsloth/gemma-3-4b-it", "bf46152c47f5dd20b896357cb51abc4c03b8ee8c", torch.bfloat16)]
    if "ONE" not in os.environ:
        for k in range(len(ALL)):
            subprocess.run([sys.executable, __file__], env={**os.environ, "ONE": str(k)})
        sys.exit()
    for name, rev, dt in [ALL[int(os.environ["ONE"])]]:
        try:
            t = time.time()
            tok = AutoTokenizer.from_pretrained(name, revision=rev)
            if tok.pad_token is None: tok.pad_token = tok.eos_token
            m = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=dt).to("cuda").eval()
            t_load = time.time() - t; t = time.time()
            chat = "it" in name.split("-") or "Instruct" in name
            def prompt(r):
                if not chat: return lm.prompt_for(r)
                return tok.apply_chat_template([{"role": "user", "content": "সংক্ষেপে বাংলায় উত্তর দিন। " + r["question"]}], tokenize=False, add_generation_prompt=True)
            tot = 0
            with torch.no_grad():
                for i in range(0, 300, 4):
                    data = []
                    for r in S[i:i + 4]:
                        p = tok(prompt(r), add_special_tokens=not chat)["input_ids"]
                        x = tok(("" if chat else " ") + cut(r), add_special_tokens=False)["input_ids"]
                        data.append((p + x, [-100] * len(p) + x))
                    x, mask, y = (v.cuda() for v in lm.pad(data, tok.pad_token_id))
                    lo = m(input_ids=x, attention_mask=mask).logits
                    tot += torch.nn.functional.cross_entropy(lo[:, :-1].float().flatten(0, 1), y[:, 1:].flatten(), ignore_index=-100, reduction="sum").item()
                say("NLL", name, "nats/word", round(tot / words, 3), "load", round(t_load), "eval", round(time.time() - t), "GB", round(torch.cuda.max_memory_allocated() / 2**30, 1))
                tok.padding_side = "left"; t = time.time()
                enc = tok([prompt(r) for r in S[:6]], return_tensors="pt", padding=True, add_special_tokens=not chat).to("cuda")
                g = m.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=tok.pad_token_id)
                for r, s in zip(S, tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                    say("GEN", name.split("/")[1], "|", r["question"], "=>", s.replace("\n", " / ")[:300])
                say("gen s", round(time.time() - t))
        except Exception as e:
            say("FAIL", name, repr(e)[:500])
        m = None; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

if ROLE == "speed":
    say("bf16_supported", torch.cuda.is_bf16_supported(), "native", torch.cuda.is_bf16_supported(including_emulation=False))
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    name, rev = "google/mt5-base", "2eb15465c5dd7f72a8f7984306ad05ebc3dd1e1f"
    try:
        tok = AutoTokenizer.from_pretrained(name, revision=rev)
        tr = lm.read("/tmp/proj/data/train.jsonl"); random.seed(1); random.shuffle(tr)
        for mode, bs, cap in (("fp32", 4, 256), ("bf16", 4, 256), ("fp32", 2, 512)):
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                m = AutoModelForSeq2SeqLM.from_pretrained(name, revision=rev).cuda().float().train()
                opt = torch.optim.AdamW(m.parameters(), lr=1e-5)
                worst = sorted(tr, key=lambda r: -len(r["answer"]))[:bs]
                acc = 32 // bs; n = 6 * acc; dt = 0
                for i in range(n + acc):  # typical batches, then one update of worst-case batches for peak memory
                    b = tr[i * bs:i * bs + bs] if i < n else worst
                    enc = tok(["Answer in Bangla: " + r["question"] for r in b], padding=True, return_tensors="pt").to("cuda")
                    y = tok(text_target=[r["answer"] for r in b], padding=True, truncation=True, max_length=cap, return_tensors="pt")["input_ids"].cuda()
                    y[y == tok.pad_token_id] = -100
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode == "bf16"):
                        loss = m(**enc, labels=y).loss
                    (loss / acc).backward()
                    if i % acc == acc - 1: opt.step(); opt.zero_grad()
                    if i in (2 * acc - 1, n - 1): torch.cuda.synchronize(); dt = time.time() - dt
                say("mT5", mode, "bs", bs, "cap", cap, "s/32 examples", round(dt / 4, 3), "=> 5 epochs h", round(dt / 4 * 13909 / 32 * 5 / 3600, 2), "GB peak", round(torch.cuda.max_memory_allocated() / 2**30, 1))
            except torch.OutOfMemoryError as e:
                say("mT5 OOM", mode, bs, cap, str(e)[:120])
            m = opt = enc = y = loss = None; gc.collect()
    except Exception as e:
        say("mT5 FAIL", repr(e)[:800])
    torch.cuda.reset_peak_memory_stats()
    try:
        sys.argv = ["lm.py", "train", "--out", "/tmp/probe_lora", "--train-file", "/tmp/proj/data/train.jsonl", "--dev-file", "", "--epochs", "1", "--max-steps", "75"]
        lm.main()
        torch.cuda.empty_cache()
        from peft import PeftModel
        tok, b = lm.load(lm.MODEL, lm.REVISION)
        m = PeftModel.from_pretrained(b, "/tmp/probe_lora/epoch1").merge_and_unload()
        t = time.time(); g = lm.generate(m, tok, S[:128], do_sample=False)
        say("lora gen 128 greedy s", round(time.time() - t, 1))
        for r in S[:10]: say("LORA75 |", r["question"], "=>", g[r["id"]][0][:300], "|| REF", r["answer"][:150])
        t = time.time(); lm.generate(m, tok, S[:64], bs=32, num_beams=4, do_sample=False)
        say("lora gen 64 beam4 s", round(time.time() - t, 1), "GB", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    except Exception as e:
        import traceback; traceback.print_exc(); say("LORA FAIL", repr(e)[:500])
say("done")
