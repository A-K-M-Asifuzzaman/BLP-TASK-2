"""Failure diagnostics that BERTScore cannot show, and a stratified review sample.

    python src/analyze.py --gold data/dev.jsonl --pred P.jsonl --out results/dev/NAME [--review 60]
Writes <out>.diag.json and, with --review, <out>.review.csv (question, reference, answer, empty label columns).
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import script_ok  # noqa: E402

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUM = re.compile(r"\d[\d,.]*")


def numbers(t):
    return {n.replace(",", "").rstrip(".") for n in NUM.findall(t.translate(BN_DIGITS))}


def ngrams(t, n):
    w = t.split()
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def flags(q, ref, ans, common):
    w, rw = ans.split(), ref.split()
    qset = set(q.split())
    g3 = ngrams(ans, 3)
    return {
        "empty": not ans.strip(),
        "not_bangla_script": bool(ans.strip()) and not script_ok(ans, "bn"),
        "much_shorter_than_ref": len(w) < 0.3 * len(rw) and len(rw) >= 10,
        "much_longer_than_ref": len(w) > 3 * max(len(rw), 5),
        "ends_mid_sentence": len(w) > 0 and not re.search(r"[।৷.?!:)\"']\s*$", ans),
        "repetition_loop": len(g3) >= 6 and len(set(g3)) / len(g3) < 0.6,
        "mostly_restates_question": len(w) > 0 and sum(x in qset for x in w) / len(w) > 0.6,
        "generic_repeated_answer": common[ans.strip()] >= 5,
        "continues_with_new_question": "প্রশ্ন:" in ans,
        "number_mismatch": bool(numbers(ref)) and bool(numbers(ans)) and not (numbers(ref) & numbers(ans)),
        "number_match": bool(numbers(ref)) and bool(numbers(ref) & numbers(ans)),
        "ref_has_number": bool(numbers(ref)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gold", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--review", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    gold = [json.loads(l) for l in open(a.gold, encoding="utf-8")]
    pred = {json.loads(l)["id"]: json.loads(l)["answer"] for l in open(a.pred, encoding="utf-8")}
    common = Counter(v.strip() for v in pred.values())
    F = [flags(g["question"], g["answer"], pred[g["id"]], common) for g in gold]
    n = len(F)
    diag = {k: sum(f[k] for f in F) / n for k in F[0]}
    has = sum(f["ref_has_number"] for f in F)
    diag["number_match_given_ref_number"] = sum(f["number_match"] for f in F) / max(1, has)
    diag["n"], diag["n_ref_has_number"] = n, has
    diag["distinct_answers"] = len(common) / n
    diag["most_common_answers"] = common.most_common(5)
    Path(a.out + ".diag.json").write_text(json.dumps(diag, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in diag.items()}, ensure_ascii=False))
    if a.review:
        rng = random.Random(a.seed)
        pick = []
        for reg in ("bd", "in"):
            pool = [g for g in gold if g["region"] == reg]
            pick += rng.sample(pool, a.review // 2)
        with open(a.out + ".review.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "region", "category", "question", "reference", "answer",
                        "label (correct/partial/wrong/unverifiable)", "error type", "note"])
            for g in pick:
                w.writerow([g["id"], g["region"], g["category"], g["question"], g["answer"], pred[g["id"]], "", "", ""])


if __name__ == "__main__":
    main()
