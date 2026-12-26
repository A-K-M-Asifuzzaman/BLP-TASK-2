"""Phase 2D on Kaggle 2xT4: decoding-length calibration of frozen System C, plus the final prediction pipeline.
Inference only. Run by the collaborator from their own account via notebooks/kaggle/p2d_collaborator.ipynb; this script
never handles credentials. Pre-registration: docs/phase2d/PREREGISTRATION.md.

    MODE=pilot    160 dev questions (seed 0), every condition: speed / memory / truncation check, never used for selection
    MODE=full     all 1,883 dev questions, every condition, then official scoring
    MODE=predict  INPUT=<questions .jsonl> COND=<condition> SPLIT=<name>: official submission for a question file
Env: PROJ (repo root), OUT (output root, default /kaggle/working), BUDGET_S (generation wall-clock cap), ADAPTER (dir).
Local CPU smoke test (tiny random model, a few questions):  P2D_TEST=1 OUT=/tmp/o python notebooks/kaggle/p2d.py
"""
import glob
import gzip
import hashlib
import json
import os
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
P = Path(os.environ.get("PROJ", Path(__file__).resolve().parents[2]))
W = Path(os.environ.get("OUT", "/kaggle/working"))
MODE = os.environ.get("MODE", "pilot")
TEST = bool(os.environ.get("P2D_TEST"))
ADAPTER_SHA = "ddc1b248714c7febbf9c6212b1044611fca5613b0099fd898f354c75e440b3d2"
DEV_CTX_SHA = "821d1a0f524e18ae349608ba97e47b80fa46aa8e33732a358b759e51c27b9c7a"
CONDITIONS = {  # pre-registered; do not edit after results exist
    "C0": {},
    "M24": {"min_new_tokens": 24},
    "M46": {"min_new_tokens": 46},
    "B4": {"num_beams": 4, "length_penalty": 1.0},
    "B4L2": {"num_beams": 4, "length_penalty": 2.0},
}
STYLE, MAX_NEW, NO_REPEAT, BS, CHUNK = "rag2", 160, 4, 16, 160
NAME = "titulm-3b-lora-2A-bn"
BUDGET_S = float(os.environ.get("BUDGET_S", {"pilot": 1800, "full": 9000}.get(MODE, 9000)))
OUTD = W / f"p2d_{MODE}" if MODE != "predict" else W / f"p2d_predict_{os.environ.get('SPLIT', 'input')}"
os.environ.setdefault("HF_HOME", "/tmp/hf")


def sh(c):
    print("+", c, flush=True)
    subprocess.run(c, shell=True, check=True)


def py(*args, stdout=None):
    """run a repo script with this interpreter; list form, safe for any path"""
    print("+", *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, stdout=stdout)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def setup():
    if TEST:
        return
    sh("pip install -q bert-score==0.3.13 rouge-score==0.1.2 sacrebleu==2.6.0 "
       "'git+https://github.com/csebuetnlp/normalizer@d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9' 2>&1 | tail -3")
    ext = P / "external/blp27_task2"
    if not ext.exists():
        q = shlex.quote(str(ext))
        sh(f"git clone -q https://github.com/AridHasan/blp27_task2 {q} && git -C {q} checkout -q de491fe8c00a0e41eaad208e9d39a6c39b483f6f")
    py(P / "scripts/prepare_data.py")  # verifies SHA-256 of train/dev/dev_test against the manifest
    # fetch the METEOR word lists once: two parallel scorers downloading them at the same time read a half-written zip
    py("-c", f"import sys; sys.path.insert(0, {str(ext)!r}); from scorer.lexical_metrics import lexical_scores; lexical_scores(['ক খ'], ['ক খ'])")
    sh("pip uninstall -y -q torchao || true")  # the image's torchao blocks peft import
    sh(f"pip freeze > {shlex.quote(str(OUTD / 'pip_freeze.txt'))}")


def find_adapter():
    if os.environ.get("ADAPTER"):
        cands = [Path(os.environ["ADAPTER"]) / "adapter_model.safetensors"]
    else:
        cands = [Path(f) for f in glob.glob("/kaggle/input/**/adapter_model.safetensors", recursive=True)]
    for f in cands:
        if f.exists() and (TEST or sha(f) == ADAPTER_SHA):
            return f.parent
    raise SystemExit("No adapter_model.safetensors with the expected SHA-256 under /kaggle/input. Add the dataset that "
                     "holds checkpoints/m01_epoch1 (see docs/phase2d/KAGGLE_RUNBOOK.md).")


def dev_rows():
    """frozen C contexts, rebuilt from shipped train-row indices: a TF-IDF rebuild is not byte-identical across library versions"""
    sys.path.insert(0, str(P / "scripts"))
    from audit_data import load
    tr, dev = load("train"), load("dev")
    c = json.loads(gzip.decompress((P / "configs/rag_dev_ctx.json.gz").read_bytes()))
    lines = [json.dumps({**r, "ctx": [[tr[j]["question"], tr[j]["answer"], x] for j, x in zip(ix, sm)], "ctx_ids": [tr[j]["id"] for j in ix]},
                        ensure_ascii=False) + "\n" for r, ix, sm in zip(dev, c["idx"], c["sim"])]
    assert hashlib.sha256("".join(lines).encode()).hexdigest() == DEV_CTX_SHA, "dev contexts differ from the Phase 2B audited build"
    rows = [json.loads(l) for l in lines]
    if MODE == "pilot" or TEST:
        rows = random.Random(0).sample(rows, 8 if TEST else 160)
    return rows


def predict_rows():
    """contexts for any question file from the train pool, question text only (references are never read)"""
    sys.path.insert(0, str(P / "scripts"))
    from audit_data import load, norm
    from build_rag import K, tfidf, top
    tr = load("train")
    qs = [{k: r[k] for k in ("id", "lang", "question") if k in r} for r in map(json.loads, open(os.environ["INPUT"], encoding="utf-8"))]
    qv, Tq = tfidf([norm(r["question"]) for r in tr])
    I, S = top(qv.transform([norm(r["question"]) for r in qs]), Tq, K)
    froz = json.loads(gzip.decompress((P / "configs/rag_dev_ctx.json.gz").read_bytes()))["idx"]
    Id, _ = top(qv.transform([norm(r["question"]) for r in load("dev")]), Tq, K)
    agree = sum(list(map(int, a[:2])) == b[:2] for a, b in zip(Id, froz)) / len(froz)
    print(f"retriever check: top-2 identical to the frozen dev contexts for {agree:.4f} of dev questions", flush=True)
    assert agree >= 0.98, "this platform's TF-IDF retrieval does not reproduce System C"
    return [{**q, "ctx": [[tr[j]["question"], tr[j]["answer"], round(float(s), 4)] for j, s in zip(I[n], S[n])]}
            for n, q in enumerate(qs)]


def worker(g):
    """one GPU: every condition over this GPU's half of the rows; resumable, chunked, time-guarded"""
    import torch
    sys.path.insert(0, str(P / "src"))
    import lm
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = [json.loads(l) for l in open(OUTD / "rows.jsonl", encoding="utf-8")][g::2]
    conds = json.loads(os.environ["CONDS"])
    deadline = T0 + BUDGET_S
    if TEST:
        tok = AutoTokenizer.from_pretrained(os.environ["TINY"])
        m = AutoModelForCausalLM.from_pretrained(os.environ["TINY"])
    else:
        tok = AutoTokenizer.from_pretrained(lm.MODEL, revision=lm.REVISION)
        m = AutoModelForCausalLM.from_pretrained(lm.MODEL, revision=lm.REVISION, dtype=torch.float16).to(lm.DEV)
    tok.pad_token = tok.eos_token
    m = PeftModel.from_pretrained(m, os.environ["ADAPTER_DIR"]).merge_and_unload().eval()
    stats = {}
    for c, kw in conds.items():
        f = OUTD / f"gen/{c}.shard{g}.jsonl"
        done = {json.loads(l)["id"] for l in open(f, encoding="utf-8")} if f.exists() else set()
        todo = [r for r in rows if r["id"] not in done]
        t = time.time()
        if lm.DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        stopped = False
        for i in range(0, len(todo), CHUNK):
            if time.time() > deadline:
                stopped = True
                break
            ch = todo[i:i + CHUNK]
            ans = lm.generate(m, tok, ch, style=STYLE, bs=BS, max_new=MAX_NEW, answer_no_repeat=NO_REPEAT, do_sample=False, **kw)
            with open(f, "a", encoding="utf-8") as o:
                for r in ch:
                    a = ans[r["id"]][0]
                    o.write(json.dumps({"id": r["id"], "answer": a, "answer_tokens": len(tok(a, add_special_tokens=False).input_ids)},
                                       ensure_ascii=False) + "\n")
        stats[c] = {"seconds": round(time.time() - t), "rows": len(rows), "done_before": len(done), "stopped_by_budget": stopped,
                    "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if lm.DEV == "cuda" else 0}
        print(f"[gpu{g}] {c} {stats[c]}", flush=True)
    (OUTD / f"gen/stats{g}.json").write_text(json.dumps(stats, indent=1))


def run_workers(rows, conds, adapter):
    (OUTD / "gen").mkdir(parents=True, exist_ok=True)
    with open(OUTD / "rows.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    env = {**os.environ, "CONDS": json.dumps(conds), "ADAPTER_DIR": str(adapter), "T0": str(T0)}
    ps = [subprocess.Popen([sys.executable, __file__], env={**env, "WORKER": str(g), "CUDA_VISIBLE_DEVICES": str(g)})
          for g in (0, 1)]
    mon = None if TEST else subprocess.Popen(f"nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader -l 30 "
                                             f">> {OUTD}/gpu_usage.csv", shell=True)
    codes = [p.wait() for p in ps]
    if mon:
        mon.kill()
    assert codes == [0, 0], f"worker exit codes {codes}"


def merged(rows, c):
    got = {}
    for g in (0, 1):
        f = OUTD / f"gen/{c}.shard{g}.jsonl"
        if f.exists():
            got |= {d["id"]: d for d in map(json.loads, open(f, encoding="utf-8"))}
    return got if set(got) == {r["id"] for r in rows} else None


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    setup()
    adapter = find_adapter()
    if MODE == "predict":
        rows, conds = predict_rows(), {os.environ.get("COND", "C0"): CONDITIONS[os.environ.get("COND", "C0")]}
    else:
        rows, conds = dev_rows(), CONDITIONS
    run_workers(rows, conds, adapter)
    sys.path.insert(0, str(P / "src"))
    import lm
    meta = {"mode": MODE, "test": TEST, "conditions": conds, "style": STYLE, "max_new": MAX_NEW, "answer_no_repeat": NO_REPEAT,
            "bs": BS, "budget_s": BUDGET_S, "n_rows": len(rows), "adapter_sha256": None if TEST else sha(adapter / "adapter_model.safetensors"),
            "model": lm.MODEL, "revision": lm.REVISION,
            "commit": subprocess.run(["git", "-C", str(P), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "workers": {g: json.loads((OUTD / f"gen/stats{g}.json").read_text()) for g in (0, 1)}, "complete": {}}
    if MODE == "predict":
        c = next(iter(conds))
        got = merged(rows, c)
        assert got, "prediction incomplete (budget guard?)"
        pred = OUTD / "predictions.jsonl"
        lm.write_task(pred, rows, {i: d["answer"] for i, d in got.items()}, NAME)
        py(P / "scripts/make_submission.py", "--pred", pred, "--questions", os.environ["INPUT"], "--out", OUTD / "submission")
    else:
        gold = OUTD / "gold.jsonl"  # the scorer needs gold ids == predicted ids
        with open(gold, "w", encoding="utf-8") as f:
            f.writelines(json.dumps({k: r[k] for k in ("id", "lang", "region", "category", "question", "answer")}, ensure_ascii=False) + "\n"
                         for r in rows)
        files = {}
        for c in conds:
            got = merged(rows, c)
            meta["complete"][c] = bool(got)
            if got:
                files[c] = {i: d["answer"] for i, d in got.items()}
                with open(OUTD / f"{c}.tokens.jsonl", "w") as f:
                    f.writelines(json.dumps({"id": i, "answer_tokens": d["answer_tokens"]}) + "\n" for i, d in got.items())
        if "C0" in files:  # pre-registered no-information length control
            files["E0"] = {r["id"]: f"{files['C0'][r['id']]} {r['question'].strip()}".strip() for r in rows}
        for c, ans in files.items():
            lm.write_task(OUTD / f"{c}.jsonl", rows, ans, NAME)
        todo = list(files)
        for i in range(0, len(todo), 2):  # two files at a time, one per GPU
            ps = [subprocess.Popen([sys.executable, str(P / "src/evaluate.py"), "--gold", str(gold), "--pred", str(OUTD / f"{c}.jsonl"),
                                    "--out", str(OUTD / c), *([] if TEST else ["--device", "cuda"])],
                                   env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g, c in enumerate(todo[i:i + 2])]
            assert [q.wait() for q in ps] == [0] * len(ps), f"scoring failed for {todo[i:i + 2]}"
        gold.unlink()  # reference text stays out of the downloadable output
        (OUTD / "rows.jsonl").unlink()
    meta["total_seconds"] = round(time.time() - T0)
    (OUTD / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("DONE", OUTD, json.dumps(meta["complete"]), meta["total_seconds"], "s", flush=True)


if __name__ == "__main__":
    if "WORKER" in os.environ:
        T0 = float(os.environ["T0"])
        worker(int(os.environ["WORKER"]))
    else:
        main()
