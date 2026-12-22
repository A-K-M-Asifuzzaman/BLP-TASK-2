"""Causal-LM fine-tuning (LoRA) and generation for 2A-bn.

    python src/lm.py train --out runs/x --epochs 3          # one adapter saved per epoch, resumable
    python src/lm.py generate --adapter runs/x/epoch2 --input data/dev.jsonl --out dev.jsonl
A small explicit loop instead of HF Trainer: T4 needs fp16 weights + fp32 LoRA + GradScaler, and length
bucketing, and Trainer's flags for those differ between transformers 4 and 5.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = "hishab/titulm-llama-3.2-3b-v2.0"
REVISION = "ce14af760eff9f6eeed2c44d35266e2e038b688a"
REGION = {"bd": "বাংলাদেশ", "in": "ভারত"}
CTX_WORDS = 40  # each retrieved answer is cut to this many words (bounds prompt length)


def prompt_for(row, style="plain"):
    """Inference prompt. Uses only fields present in the blind test file; never the answer."""
    if style.startswith("rag"):  # "rag3": the 3 most similar TRAIN QA pairs, most similar placed last
        shots = "".join(f"প্রশ্ন: {q.strip()}\nউত্তর: {' '.join(a.split()[:CTX_WORDS])}\n\n"
                        for q, a, _ in reversed(row["ctx"][:int(style[3:])]))
        return shots + f"প্রশ্ন: {row['question'].strip()}\nউত্তর:"
    if style == "region":
        return f"অঞ্চল: {REGION[row['region']]}\nপ্রশ্ন: {row['question'].strip()}\nউত্তর:"
    return f"প্রশ্ন: {row['question'].strip()}\nউত্তর:"


def encode(tok, row, style, max_len):
    """input ids + labels; the prompt is masked so loss covers only ' answer<eos>'."""
    p = tok(prompt_for(row, style))["input_ids"]
    if tok.eos_token_id is not None and p and p[-1] == tok.eos_token_id:
        p = p[:-1]
    a = tok(" " + row["answer"].strip(), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    a = a[:max_len - len(p)]  # an over-long answer loses its tail AND its eos, so it never teaches early stopping
    return p + a, [-100] * len(p) + a


def pad(batch, pad_id):
    n = max(len(x) for x, _ in batch)
    return (torch.tensor([x + [pad_id] * (n - len(x)) for x, _ in batch]),
            torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in batch]),
            torch.tensor([y + [-100] * (n - len(y)) for _, y in batch]))


def batches(data, bs, rng):
    """shuffle, sort by length inside 50-batch windows, shuffle batch order"""
    order = list(range(len(data)))
    rng.shuffle(order)
    out = []
    for i in range(0, len(order), bs * 50):
        w = sorted(order[i:i + bs * 50], key=lambda k: len(data[k][0]))
        out += [w[j:j + bs] for j in range(0, len(w), bs)]
    rng.shuffle(out)
    i = max(range(len(out)), key=lambda j: max(len(data[k][0]) for k in out[j]))
    out.insert(0, out.pop(i))  # longest batch first: an OOM shows in the first second, not after 20 minutes
    return out


def load(model, revision, dtype=torch.float16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=dtype if DEV == "cuda" else torch.float32).to(DEV)
    m.config.use_cache = False
    return tok, m


@torch.no_grad()
def nll(m, tok, data, bs=8):
    """(mean nats per answer token, total nats)"""
    m.eval()
    tot = n = 0
    for i in range(0, len(data), bs):
        x, mask, y = (t.to(DEV) for t in pad(data[i:i + bs], tok.pad_token_id))
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            lo = m(input_ids=x, attention_mask=mask).logits
        l = torch.nn.functional.cross_entropy(lo[:, :-1].float().flatten(0, 1), y[:, 1:].flatten(),
                                              ignore_index=-100, reduction="sum")
        tot, n = tot + l.item(), n + (y[:, 1:] != -100).sum().item()
    m.train()
    return tot / n, tot


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def train(a):
    """Single GPU, or DDP under torchrun (each rank takes every world-th batch; effective batch = bs*accum*world)."""
    from peft import LoraConfig, PeftModel, get_peft_model
    rank, world = rank_world()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, base = load(a.model, a.revision)
    rows = read(a.train_file)
    assert all(r["lang"] == "bn" for r in rows) and "dev_test" not in a.train_file
    data = [encode(tok, r, a.style, a.max_len) for r in rows]
    dev = [encode(tok, r, a.style, a.max_len) for r in read(a.dev_file)] if a.dev_file else []
    done = sorted(out.glob("epoch*/state.pt"))
    if done:
        m = PeftModel.from_pretrained(base, done[-1].parent, is_trainable=True)
    else:
        m = get_peft_model(base, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                            "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in m.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    net = torch.nn.parallel.DistributedDataParallel(m, device_ids=[rank] if DEV == "cuda" else None) if world > 1 else m
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == "cuda")
    per_epoch = math.ceil(len(data) / a.bs / world / a.accum)
    total = max(1, int(per_epoch * a.epochs))
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
    start = 0
    if done:
        st = torch.load(done[-1])
        opt.load_state_dict(st["opt"]), scaler.load_state_dict(st["scaler"]), sched.load_state_dict(st["sched"])
        start = st["epoch"]
    logf = open(out / "log.jsonl", "a") if rank == 0 else None

    def log(**k):
        if rank == 0:
            print(k, flush=True)
            logf.write(json.dumps(k) + "\n"), logf.flush()

    log(config=vars(a), world=world, n_train=len(data), trainable=sum(p.numel() for p in params), steps=total,
        truncated=sum(y[-1] != tok.eos_token_id for _, y in data))
    t0, step, stopped = time.time(), start * per_epoch, False
    net.train()
    for ep in range(start, math.ceil(a.epochs)):
        bl = batches(data, a.bs, random.Random(a.seed + ep))  # same list on every rank
        bl = bl[:len(bl) - len(bl) % world][rank::world]
        run, k = 0.0, 0
        for bi, b in enumerate(bl):
            x, mask, y = (t.to(DEV) for t in pad([data[i] for i in b], tok.pad_token_id))
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
                loss = net(input_ids=x, attention_mask=mask, labels=y).loss
            scaler.scale(loss / a.accum).backward()
            run, k = run + loss.item(), k + 1
            if (bi + 1) % a.accum == 0 or bi + 1 == len(bl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt), scaler.update(), opt.zero_grad(set_to_none=True), sched.step()
                step += 1
                if step % 25 == 0:
                    log(step=step, epoch=round(ep + (bi + 1) / len(bl), 3), loss=round(run / k, 4),
                        lr=sched.get_last_lr()[0], s=round(time.time() - t0), scale=scaler.get_scale(),
                        peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEV == "cuda" else 0)
                    run, k = 0.0, 0
                # every rank must agree on stopping, or DDP hangs
                stop = torch.tensor(float(step >= total or (a.max_steps and step >= a.max_steps)
                                          or (a.stop_at and time.time() > a.stop_at)), device=DEV)
                if world > 1:
                    dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                if stop.item():
                    stopped = bi + 1 < len(bl) and not (a.max_steps and step >= a.max_steps)
                    break
        d = out / (f"epoch{ep + 1}" + ("_partial" if stopped else ""))
        if rank == 0:
            m.save_pretrained(d)
            torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep + 1}, d / "state.pt")
            try:  # a failed diagnostic must never cost the saved adapter
                dl = round(nll(m, tok, dev)[0], 4) if dev else None
            except torch.OutOfMemoryError:
                dl = "OOM"
            m.train()
            log(epoch_done=ep + 1, dev_loss=dl, s=round(time.time() - t0),
                peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEV == "cuda" else 0)
        if world > 1:
            dist.barrier()
        if stopped or (a.max_steps and step >= a.max_steps):
            log(stopped_early=bool(stopped), step=step)
            break
    return m, tok


class NoRepeatInAnswer:
    """Ban any token that would repeat an n-gram already present in the generated answer.
    Unlike HF's no_repeat_ngram_size it ignores the prompt, so restating words of the question stays possible."""

    def __init__(self, n, prompt_len):
        self.n, self.p = n, prompt_len

    def __call__(self, input_ids, scores):
        for b, row in enumerate(input_ids[:, self.p:].tolist()):
            if len(row) < self.n:
                continue
            prefix = tuple(row[-(self.n - 1):])
            banned = {row[i + self.n - 1] for i in range(len(row) - self.n + 1) if tuple(row[i:i + self.n - 1]) == prefix}
            if banned:
                scores[b, list(banned)] = -float("inf")
        return scores


@torch.no_grad()
def generate(m, tok, rows, style="plain", bs=64, max_new=256, answer_no_repeat=0, **kw):
    """{id: [answers]}; num_return_sequences > 1 returns several. Longest prompts first (OOM shows at once)."""
    m.eval()
    tok.padding_side = "left"
    order = sorted(rows, key=lambda r: -len(prompt_for(r, style)))
    out, t0 = {}, time.time()
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        enc = tok([prompt_for(r, style) for r in b], return_tensors="pt", padding=True).to(DEV)
        if answer_no_repeat:
            from transformers import LogitsProcessorList
            kw["logits_processor"] = LogitsProcessorList([NoRepeatInAnswer(answer_no_repeat, enc["input_ids"].shape[1])])
        g = m.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, use_cache=True, **kw)
        txt = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True,
                               clean_up_tokenization_spaces=False)  # default cleanup eats real spaces before . ? !
        n = len(txt) // len(b)
        for j, r in enumerate(b):
            out[r["id"]] = [clean(t) for t in txt[j * n:(j + 1) * n]]
        if i // bs % 10 == 0:
            print(f"gen {i + len(b)}/{len(order)} {time.time() - t0:.0f}s", flush=True)
    return out


def clean(t):
    """cut a runaway continuation that starts a new Q/A pair; never touches normal answers"""
    return t.split("\nপ্রশ্ন:")[0].strip()


def write_task(path, rows, answers, name):
    """official submission format"""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "subtask": "2A", "lang": "bn", "answer": answers[r["id"]],
                                "model": name}, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "generate"])
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--style", default="plain", help="plain | region | ragK")
    p.add_argument("--out", required=True)
    p.add_argument("--train-file", default="data/train.jsonl")
    p.add_argument("--dev-file", default="data/dev.jsonl")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stop-at", type=float, default=0, help="unix time: save a partial epoch and stop (budget guard)")
    p.add_argument("--adapter")
    p.add_argument("--input")
    p.add_argument("--name", default="titulm-3b-lora-2A-bn")
    p.add_argument("--beams", type=int, default=1)
    a = p.parse_args()
    if a.cmd == "train":
        return train(a)
    from peft import PeftModel
    tok, m = load(a.model, a.revision)
    if a.adapter:
        m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload()
    rows = read(a.input)
    ans = generate(m, tok, rows, a.style, num_beams=a.beams, do_sample=False)
    write_task(a.out, rows, {k: v[0] for k, v in ans.items()}, a.name)


if __name__ == "__main__":
    main()
