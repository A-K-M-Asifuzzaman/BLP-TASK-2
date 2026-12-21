"""Score predictions with the UNMODIFIED official scorer and keep per-item scores for error analysis.

    python src/evaluate.py --gold data/dev.jsonl --pred task.jsonl --out results/dev/<name>
Writes <out>.json (corpus metrics + slices) and <out>.items.jsonl (per item, no reference text).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "external/blp27_task2"
sys.path.insert(0, str(OFFICIAL))
from format_checker.task import check_format, read_jsonl  # noqa: E402
from scorer.bertscore import get_scorer  # noqa: E402
from scorer.lexical_metrics import lexical_scores  # noqa: E402
from scorer.task import script_ok  # noqa: E402

BANGLABERT_REVISION = "9ce791f330578f50da6bc52b54205166fb5d1c8c"
_SCORER = {}


def bertscore(cands, refs, device=None, batch_size=32):
    key = (device, batch_size)
    if key not in _SCORER:
        _SCORER[key] = get_scorer("bn", batch_size=batch_size, device=device)
    return _SCORER[key].score(cands, refs)


def evaluate(gold_path, pred_path, device=None, flags=None):
    if not check_format(str(pred_path), test_file=str(gold_path)):
        raise ValueError("official format checker rejected the file")
    gold = {r["id"]: r for r in read_jsonl(str(gold_path))}
    pred = {r["id"]: r["answer"] for r in read_jsonl(str(pred_path)) if r["subtask"] == "2A" and r["lang"] == "bn"}
    ids = list(gold)
    c, r = [pred[i] for i in ids], [gold[i]["answer"] for i in ids]
    P, R, F = bertscore(c, r, device)

    def corpus(idx):
        n = len(idx)
        cc, rr = [c[i] for i in idx], [r[i] for i in idx]
        return {"n": n, "bertscore_f1": sum(F[i] for i in idx) / n, "bertscore_precision": sum(P[i] for i in idx) / n,
                "bertscore_recall": sum(R[i] for i in idx) / n, **lexical_scores(cc, rr),
                "script_fidelity": sum(script_ok(x, "bn") for x in cc) / n,
                "answer_words_mean": sum(len(x.split()) for x in cc) / n,
                "ref_words_mean": sum(len(x.split()) for x in rr) / n}

    slices = defaultdict(list)
    for k, i in enumerate(ids):
        slices["region=" + gold[i]["region"]].append(k)
        slices["category=" + gold[i]["category"]].append(k)
        if flags:
            slices["overlap=" + flags[i]].append(k)
        w = len(gold[i]["answer"].split())
        slices["ref_len=" + ("1-3" if w <= 3 else "4-15" if w <= 15 else "16-40" if w <= 40 else ">40")].append(k)
    items = [{"id": i, "p": P[k], "r": R[k], "f1": F[k], "words": len(c[k].split()),
              "ref_words": len(r[k].split()), "region": gold[i]["region"], "category": gold[i]["category"],
              **({"overlap": flags[i]} if flags else {})} for k, i in enumerate(ids)]
    return {"overall": corpus(range(len(ids))), "slices": {s: corpus(v) for s, v in sorted(slices.items())}}, items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gold", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device")
    p.add_argument("--flags", help="json {id: overlap-class} from scripts/audit_data.py")
    a = p.parse_args()
    res, items = evaluate(a.gold, a.pred, a.device, json.load(open(a.flags)) if a.flags else None)
    res["config"] = {"gold": a.gold, "pred": a.pred, "encoder": "csebuetnlp/banglabert@" + BANGLABERT_REVISION, "layer": 9}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    with open(a.out + ".items.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in items)
    print(a.out, {k: round(v, 4) for k, v in res["overall"].items()})


if __name__ == "__main__":
    main()
