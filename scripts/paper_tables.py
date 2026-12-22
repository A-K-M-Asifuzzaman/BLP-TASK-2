"""Generate every numeric table of the paper from committed result files (no number is typed by hand).

    python scripts/paper_tables.py        # writes paper/generated/*.tex
The Phase 2D table says "pending" until results/phase2d/kaggle/p2d_full/report.json exists.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/generated"
REPORT_2D = ROOT / "results/phase2d/kaggle/p2d_full/report.json"
J = lambda p: json.load(open(ROOT / p))  # noqa: E731
f4 = lambda x: "--" if x is None else f"{x:.4f}".lstrip("0")  # noqa: E731
sg = lambda x: ("+" if x >= 0 else "$-$") + f"{abs(x):.4f}".lstrip("0")  # noqa: E731
ci = lambda b: f"{sg(b['diff'])} [{sg(b['ci95'][0])}, {sg(b['ci95'][1])}]"  # noqa: E731

MAIN = [  # label, dev prefix, dev-test prefix
    ("Copy nearest train answer", "results/dev/knn1_train", "results/dev_test/knn1_train"),
    ("mT5-base, 1 epoch (partial)", "results/dev/mt5_1ep", "results/dev_test/mt5_1ep"),
    ("TituLM-3B LoRA", "results/dev/m01", "results/dev_test/m01"),
    ("\\quad + answer-only 4-gram ban", "results/dev/m01_ansrep4", "results/dev_test/m01_ansrep4"),
    ("\\quad\\textbf{+ TF-IDF pairs, $K{=}2$ (\\textsc{Base})}", "results/phase2b/dev/C", "results/phase2b/dev_test/C"),
    ("\\quad + TF-IDF pairs, $K{=}4$", "results/phase2c/dev/D", None),
    ("\\quad + dense pairs, $K{=}2$", "results/phase2c/dev/E", None),
    ("\\quad + dense pairs, $K{=}4$", "results/phase2c/dev/F", None),
    ("\\quad + hybrid pairs, $K{=}2$", "results/phase2c/dev/G", None),
    ("\\quad + shuffled TF-IDF pairs, $K{=}2$", "results/phase2b/dev/C-shuf", None),
    ("Retrieval-trained LoRA, $K{=}2$", "results/phase2b/dev/D", None),
]


def none_f1(path):
    return J(path + ".json")["slices"]["overlap=none"]["bertscore_f1"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, d, t in MAIN:
        o = J(d + ".json")["overall"]
        tt = (f4(J(t + ".json")["overall"]["bertscore_f1"]), f4(none_f1(t))) if t else ("--", "--")
        rows.append(f"{name} & {f4(o['bertscore_f1'])} & {f4(o['bertscore_precision'])} & {f4(o['bertscore_recall'])} & "
                    f"{f4(o['rougeL'])} & {f4(none_f1(d))} & {tt[0]} & {tt[1]} \\\\")
    rows.append("\\midrule\nmT5-base, organisers' figure & -- & -- & -- & -- & -- & .5081 & -- \\\\")
    (OUT / "main.tex").write_text("\n".join(rows) + "\n")

    r = J("results/phase2c/report_dev.json")
    lab = {"D": "TF-IDF, $K{=}4$", "E": "Dense, $K{=}2$", "F": "Dense, $K{=}4$", "G": "Hybrid, $K{=}2$"}
    rows = []
    for x, n in lab.items():
        p, q = r["primary"][f"{x}-C"], r["pairs"][f"{x}-C"]
        rows.append(f"{n} & {ci(p)} & {p['p_holm']:.3f} & {ci(q['none&semantic=clean'])} & {ci(q['none&semantic=twin'])} \\\\")
    rows.append("\\midrule")
    for k, n in (("F-F-shuf", "Dense $K{=}4$ vs.\\ shuffled"), ("F-F-mix4", "Dense $K{=}4$ vs.\\ 2 real + 2 shuffled")):
        q = r["pairs"][k]
        rows.append(f"{n} & {ci(q['overlap=none'])} & -- & {ci(q['none&semantic=clean'])} & {ci(q['none&semantic=twin'])} \\\\")
    (OUT / "retrieval.tex").write_text("\n".join(rows) + "\n")

    p = REPORT_2D
    lab = {"C0": "Greedy (\\textsc{Base})", "M24": "Greedy, min.\\ 24 tokens", "M46": "Greedy, min.\\ 46 tokens", "B4": "Beam 4",
           "B4L2": "Beam 4, length penalty 2", "E0": "Greedy + question echo (control)"}
    if p.exists():
        r, rows = json.load(open(p)), []
        for x, n in lab.items():
            if x not in r["quality"]:
                rows.append(f"{n} & \\multicolumn{{5}}{{c}}{{not run (budget guard)}} \\\\")
                continue
            q = r["quality"][x]
            d = r["primary"].get(f"{x}-C0") or (r["pairs"][f"{x}-C0"]["none&semantic=clean"] if x != "C0" else None)
            rows.append(f"{n} & {f4(q['bertscore_f1'])} & {f4(q['precision'])} & {f4(q['recall'])} & {q['words_mean']:.1f} & {ci(d) if d else '--'} \\\\")
    else:
        rows = [f"{n} & \\multicolumn{{5}}{{c}}{{\\textit{{pending: not yet run}}}} \\\\" for n in lab.values()]
    (OUT / "decoding.tex").write_text("\n".join(rows) + "\n")
    print("\n".join(f"== {f.name}\n{f.read_text()}" for f in sorted(OUT.glob("*.tex"))))


if __name__ == "__main__":
    main()
