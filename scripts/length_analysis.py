"""Why does System C score lower when the reference is long? Exploratory, post hoc, dev only, from stored outputs
(CPU, no model). Used for no decision; Phase 2D is unchanged. Discussion: docs/phase2d/EXPLORATORY_LENGTH.md

    python scripts/length_analysis.py      # writes results/phase2b/length_analysis_dev.json
"""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = lambda f: [json.loads(x) for x in open(ROOT / f, encoding="utf-8")]  # noqa: E731
nfc = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731  (one encoding for letters such as "য়")
words = lambda s: re.findall(r"[\u0980-\u09ff\w]+", nfc(s).replace("\u0964", " "))  # noqa: E731
dev = rows("data/rag/dev.jsonl")  # question, reference and the two retrieved training pairs shown to C
ids = [r["id"] for r in dev]
RUNS = {"C": "results/phase2b/dev/C", "copy": "results/dev/knn1_train", "no_retrieval": "results/dev/m01_ansrep4",
        "shuffled": "results/phase2b/dev/C-shuf", "D": "results/phase2b/dev/D"}
S = {k: {x["id"]: x for x in rows(v + ".items.jsonl")} for k, v in RUNS.items()}
A = {k: {x["id"]: x["answer"] for x in rows(v + ".jsonl")} for k, v in RUNS.items()}
get = lambda k, c: np.array([S[k][i][c] for i in ids], float)  # noqa: E731
rng = np.random.default_rng(0)
ref, F, W = get("C", "ref_words"), get("C", "f1"), get("C", "words")
sem = json.load(open(ROOT / "configs/flags_semtwin_dev.json"))
clean = np.array([S["C"][i]["overlap"] == "none" and sem[i] == "clean" for i in ids])
BINS = {"1-5": (1, 5), "6-15": (6, 15), "16-30": (16, 30), "31-60": (31, 60), "over 60": (61, 10**9)}
common = {w for w, _ in Counter(w for r in rows("data/train.jsonl") for w in words(r["answer"])).most_common(200)}
content = lambda s: set(words(s)) - common  # noqa: E731


def share(a, b):
    return len(a & b) / len(a) if a else np.nan


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    b = np.array([rng.choice(x, len(x)).mean() for _ in range(2000)])
    return {"n": len(x), "mean": round(float(x.mean()), 4), "ci95": [round(float(v), 4) for v in np.percentile(b, [2.5, 97.5])]}


def ranks(x):
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[inv]


def spearman(x, y):
    f = lambda i: np.corrcoef(ranks(x[i]), ranks(y[i]))[0, 1]  # noqa: E731
    b = [f(rng.integers(0, len(x), len(x))) for _ in range(500)]
    return {"n": len(x), "rho": round(float(f(np.arange(len(x)))), 3), "ci95": [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])]}


refc = [content(r["answer"]) for r in dev]
ansc = [content(A["C"][i]) for i in ids]
ctxc = [content(json.dumps(r["ctx"], ensure_ascii=False)) for r in dev]
qc = [content(r["question"]) for r in dev]
evidence = np.array([share(a - q, c) for a, c, q in zip(refc, ctxc, qc)])  # reference words, not in the question, shown to the model
kept = np.array([share(a - q, c) for a, c, q in zip(refc, ansc, qc)])  # ... that the answer contains
used = np.array([share((a & c) - q, n) for a, c, n, q in zip(refc, ctxc, ansc, qc)])  # ... shown and then used
beyond = np.array([share(n - q, a) for n, a, q in zip(ansc, refc, qc)])  # answer words (not question) that the reference supports
num = lambda s: set(re.findall(r"\d+", s.translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))))  # noqa: E731
rn, an = [num(r["answer"]) for r in dev], [num(A["C"][i]) for i in ids]
stop = lambda s: bool(re.search(r"[।?!.\"')]\s*$", s))  # noqa: E731
KIND = {k: re.compile(nfc(p)) for k, p in {  # matched against whole words: "কার" must not match "সরকার"
    "why/how": "কেন|কেনো|কীভাবে|কিভাবে|কেমন.*", "how many": "কত.*|কয়|কয়টি|কয়টা|কয়জন",
    "who/when/where/which": "কে|কারা|কার|কাকে|কাদের|কবে|কখন|কোথায়|কোন|কোনটি|কোনটা|কোনগুলি|কোনগুলো"}.items()}
kind = np.array([next((k for k, p in KIND.items() if any(p.fullmatch(w) for w in words(r["question"]))), "what/other") for r in dev])
out = {"note": "exploratory, post hoc, dev only; no decision depends on it", "bins_by_reference_words": {}}
for name, (lo, hi) in BINS.items():
    m = (ref >= lo) & (ref <= hi)
    out["bins_by_reference_words"][name] = {
        "n": int(m.sum()), "n_clean": int((m & clean).sum()),
        "scores": {k: {c: round(float(get(k, c)[m].mean()), 4) for c in ("p", "r", "f1", "words")} for k in RUNS},
        "scores_clean": {k: {c: round(float(get(k, c)[m & clean].mean()), 4) for c in ("p", "r", "f1", "words")} for k in RUNS},
        "C_minus_copy_f1": ci((F - get("copy", "f1"))[m]), "C_minus_copy_f1_clean": ci((F - get("copy", "f1"))[m & clean]),
        "C_words_median": float(np.median(W[m])), "f1_vs_answer_words": spearman(W[m], F[m]), "p_vs_answer_words": spearman(W[m], get("C", "p")[m]),
        "r_vs_answer_words": spearman(W[m], get("C", "r")[m]),
        "reference_content_shown": ci(evidence[m]), "reference_content_in_answer": ci(kept[m]), "shown_content_used": ci(used[m]),
        "answer_content_in_reference": ci(beyond[m])}
has = np.array([bool(x) for x in rn])
out["numbers"] = {"references_with_number": int(has.sum()), "all_present_in_answer": round(float(np.mean([a <= b for a, b in zip(rn, an) if a])), 4),
                  "answer_has_no_number": round(float(np.mean([not b for a, b in zip(rn, an) if a])), 4),
                  "answer_has_only_other_numbers": round(float(np.mean([bool(b) and not a & b for a, b in zip(rn, an) if a])), 4)}
from tokenizers import Tokenizer  # noqa: E402

tj = next((Path.home() / ".cache/huggingface/hub/models--hishab--titulm-llama-3.2-3b-v2.0/snapshots").glob("*/tokenizer.json"))
tok = Tokenizer.from_file(str(tj))
nt = np.array([len(e.ids) for e in tok.encode_batch([A["C"][i] for i in ids], add_special_tokens=False)])
trw = [len(r["answer"].split()) for r in rows("data/train.jsonl")]
out["termination"] = {"at_or_near_160_token_cap": int((nt >= 155).sum()), "answer_tokens_median": float(np.median(nt)),
                      "below_24_tokens": round(float((nt < 24).mean()), 4), "below_46_tokens": round(float((nt < 46).mean()), 4),
                      "words_median": {"answer": float(np.median(W)), "reference": float(np.median(ref)), "training_answer": float(np.median(trw))},
                      "at_most_one_sentence": {"answer": round(float(np.mean([A["C"][i].count("।") <= 1 for i in ids])), 4),
                                               "reference": round(float(np.mean([r["answer"].count("।") <= 1 for r in dev])), 4)},
                      "no_final_punctuation": {"answer": round(float(np.mean([not stop(A["C"][i]) for i in ids])), 4),
                                               "reference": round(float(np.mean([not stop(r["answer"]) for r in dev])), 4)}}
qw = np.array([len(r["question"].split()) for r in dev], float)
out["question"] = {"f1_vs_question_words": spearman(qw, F), "reference_words_vs_question_words": spearman(qw, ref),
                   "kind": {k: {"n": int((kind == k).sum()), "f1": round(float(F[kind == k].mean()), 4), "reference_words_median": float(np.median(ref[kind == k])),
                                "answer_words_median": float(np.median(W[kind == k]))} for k in sorted(set(kind))}}
# same question, two systems of similar quality: does the longer answer score higher?
dl, df = np.log(get("D", "words").clip(1) / W.clip(1)), get("D", "f1") - F
out["same_question_D_vs_C"] = {n: {"longer_by_1.5x": ci((df)[(dl > np.log(1.5)) & m]), "shorter_by_1.5x": ci(df[(dl < -np.log(1.5)) & m])}
                               for n, m in {"all": ref > 0, "reference up to 15 words": ref <= 15, "reference over 30 words": ref > 30}.items()}
# metric behaviour: scores by answer/reference length ratio, clean questions, for C and for the copy control (whose answers ignore the question's length)
out["by_length_ratio_clean"] = {k: {f"{lo}-{hi}": {"n": int(m.sum())} | {c: round(float(get(k, c)[m].mean()), 4) for c in ("p", "r", "f1")}
                                    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 1), (1, 2), (2, 999))
                                    for m in [clean & (get(k, "words") / ref >= lo) & (get(k, "words") / ref < hi)]} for k in ("C", "copy")}


def linear(mask):
    """joint linear model of F1; for each predictor the drop in R2 when it is removed"""
    ok = mask & ~np.isnan(evidence)
    z = lambda x: (x[ok] - x[ok].mean()) / x[ok].std()  # noqa: E731
    P = {"log reference words": z(np.log(ref)), "evidence shown": z(evidence), "log question words": z(np.log(qw)), "log answer words": z(np.log(W.clip(1)))}
    P |= {f"kind: {k}": (kind[ok] == k).astype(float) for k in KIND}

    def fit(names, idx=slice(None)):
        X, y = np.column_stack([np.ones(ok.sum())] + [P[n] for n in names])[idx], F[ok][idx]
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        return 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum(), b
    full, b = fit(list(P))
    boot = np.array([fit(list(P), rng.integers(0, ok.sum(), ok.sum()))[1] for _ in range(1000)])
    return {"n": int(ok.sum()), "r2": round(float(full), 4), "terms": {
        n: {"coef": round(float(b[j + 1]), 4), "ci95": [round(float(v), 4) for v in np.percentile(boot[:, j + 1], [2.5, 97.5])],
            "r2_lost_if_removed": round(float(full - fit([m for m in P if m != n])[0]), 4)} for j, n in enumerate(P)}}


out["linear_model_of_f1"] = {"all": linear(ref > 0), "clean": linear(clean)}  # coefficients per SD, or against "what/other" for kinds
(ROOT / "results/phase2b/length_analysis_dev.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    for n, v in out["bins_by_reference_words"].items():
        print(n, {k: x if not isinstance(x, dict) or k.startswith("scores") is False else {s: list(y.values()) for s, y in x.items()} for k, x in v.items()})
    print(json.dumps({k: v for k, v in out.items() if k != "bins_by_reference_words"}, indent=1, ensure_ascii=False))
