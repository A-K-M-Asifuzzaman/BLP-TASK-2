"""Data audit: distributions, malformed rows, duplicates, cross-split overlap. Also writes
data/flags_<split>.json {id: exact|near|none}: how close each question is to a TRAIN question.

near = char 3-5-gram TF-IDF cosine >= 0.8 on normalised questions (threshold inspected by hand, see DATA_AUDIT.md).
"""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
NEAR = 0.8
TIME = re.compile(r"বর্তমান|এখন|আজ|আগামী|সর্বশেষ|নতুন|এ বছর|এই বছর|২০[১২]\d|20[12]\d|দাম|মূল্য|কত টাকা")
PLACE = re.compile(r"বাংলাদেশ|ভারত|কলকাতা|ঢাকা|পশ্চিমবঙ্গ|আমাদের দেশ|এখানে|কাছাকাছি|নিকটতম")
JUNK = re.compile(r"http|www\.|YouTube|\.com|লাইভ:|আরও পড়ুন|\.\.\.$|…$", re.I)


def norm(t):
    t = unicodedata.normalize("NFC", t)
    return re.sub(r"[^\w\u0980-\u09ff]+", " ", re.sub("[\u200b-\u200f\ufeff]", "", t)).strip().lower()


def load(s):
    return [json.loads(l) for l in open(ROOT / f"data/{s}.jsonl", encoding="utf-8")]


def nearest(train_q, q, k=1):
    """top-k (index, cosine) of train questions for each q; chunked sparse dot product"""
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, dtype=np.float32)
    T = v.fit_transform(train_q)
    idx, sim = [], []
    for i in range(0, len(q), 500):
        s = (v.transform(q[i:i + 500]) @ T.T).toarray()
        top = np.argsort(-s, axis=1)[:, :k]
        idx.append(top)
        sim.append(np.take_along_axis(s, top, 1))
    return np.vstack(idx), np.vstack(sim)


def pct(x):
    return {str(p): float(np.percentile(x, p)) for p in (1, 5, 25, 50, 75, 95, 99, 100)} | {"mean": float(np.mean(x))}


def main():
    D = {s: load(s) for s in ("train", "dev", "dev_test")}
    N = {s: [norm(r["question"]) for r in D[s]] for s in D}
    out = {}
    for s, rows in D.items():
        a = [r["answer"] for r in rows]
        by_q = defaultdict(set)
        for q, r in zip(N[s], rows):
            by_q[q].add(norm(r["answer"]))
        ans = Counter(norm(x) for x in a)
        out[s] = {
            "rows": len(rows), "region": Counter(r["region"] for r in rows),
            "category": dict(Counter(r["category"] for r in rows).most_common()),
            "question_words": pct([len(r["question"].split()) for r in rows]),
            "answer_words": pct([len(x.split()) for x in a]),
            "answers_1_3_words": sum(len(x.split()) <= 3 for x in a),
            "answers_over_150_words": sum(len(x.split()) > 150 for x in a),
            "empty_answers": sum(not x.strip() for x in a),
            "answers_without_bengali_script": sum(not re.search("[\u0980-\u09ff]", x) for x in a),
            "answers_web_artifacts": sum(bool(JUNK.search(x)) for x in a),
            "answers_no_final_punct": sum(not re.search(r"[।৷.?!|]\s*$", x) for x in a),
            "question_equals_answer": sum(norm(r["question"]) == norm(r["answer"]) for r in rows),
            "duplicate_question_rows": len(rows) - len(by_q),
            "duplicate_questions_with_conflicting_answers": sum(len(v) > 1 for v in by_q.values()),
            "rows_sharing_an_answer": sum(c for c in ans.values() if c > 1),
            "time_sensitive_questions": sum(bool(TIME.search(r["question"])) for r in rows),
            "place_named_questions": sum(bool(PLACE.search(r["question"])) for r in rows)}
    q2 = defaultdict(set)
    for q, r in zip(N["train"], D["train"]):
        q2[q].add(r["region"])
    out["train"]["questions_in_both_regions"] = sum(len(v) > 1 for v in q2.values())
    train_ans = {norm(r["answer"]) for r in D["train"]}
    for s in ("dev", "dev_test"):
        idx, sim = nearest(N["train"], N[s])
        tq, flags = set(N["train"]), {}
        same = Counter()
        for k, r in enumerate(D[s]):
            c = "exact" if N[s][k] in tq else "near" if sim[k, 0] >= NEAR else "none"
            flags[r["id"]] = c
            same[c] += norm(D["train"][idx[k, 0]]["answer"]) == norm(r["answer"])
        json.dump(flags, open(ROOT / f"data/flags_{s}.json", "w"))
        cnt = Counter(flags.values())
        out[s]["overlap_with_train"] = {
            "question": cnt, "nearest_train_answer_identical": same,
            "answer_verbatim_in_train": sum(norm(r["answer"]) in train_ans for r in D[s]),
            "answer_verbatim_in_train_over_5_words": sum(norm(r["answer"]) in train_ans and len(r["answer"].split()) > 5 for r in D[s]),
            "nearest_question_cosine": pct(sim[:, 0])}
    out["dev_vs_dev_test_exact_questions"] = sum(q in set(N["dev"]) for q in N["dev_test"])
    p = ROOT / "results/data_audit.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(p.read_text())


if __name__ == "__main__":
    main()
