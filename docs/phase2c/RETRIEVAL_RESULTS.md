# Phase 2C results: stronger retrieval, frozen generator (dev only)

The pre-registration was committed in `c8bac93` before any generation. The analysis is `scripts/p2c_report.py`, exactly
as frozen there; its output is `results/phase2c/report_dev.json`. Every number here is official BERTScore F1 on the
1,883 dev questions. **Dev-test was not used.**

## 1. Systems

All systems use the same generator (I1b), greedy decoding, the answer-only 4-gram ban and the official scorer.

| | Evidence | Dev F1 | no-overlap F1 (n=1,239) | Script fidelity | Degenerate | Copies context | Prompt tokens mean / p95 | Gen s (Mac, bs 16) |
|---|---|---|---|---|---|---|---|---|
| A | none | 0.5126 | 0.5085 | 0.991 | 0.7% | n/a | 15 / n/a | 1,019 |
| B | copy-nearest | 0.5209 | 0.4832 | 0.992 | 0.5% | 100% | n/a | n/a |
| **C** | TF-IDF, K=2 | 0.5441 | 0.5286 | 0.990 | 0.6% | 18.5% | 129 / 183 | 2,531 |
| D | TF-IDF, K=4 | 0.5477 | 0.5313 | 0.991 | 0.6% | 23.6% | 243 / 331 | 2,270 |
| E | dense e5, K=2 | 0.5518 | 0.5359 | 0.994 | 0.4% | 23.3% | 129 / 188 | 1,722 |
| **F** | dense e5, K=4 | **0.5538** | **0.5387** | 0.993 | 0.4% | 30.8% | 244 / 341 | 2,670 |
| G | hybrid RRF, K=2 | 0.5481 | 0.5348 | 0.992 | 0.5% | 22.8% | 129 / 185 | 1,797 |
| C-shuf | another row's TF-IDF top-2 | 0.5101 | n/a | 0.994 | 0.4% | 0.2% | n/a | 1,553 |
| F-shuf | another row's dense top-4 | 0.5091 | n/a | 0.994 | 0.5% | 0.2% | about F | 2,006 |
| F-mix4 | own dense top-2 + 2 shuffled | 0.5531 | n/a | 0.994 | 0.4% | 26.6% | about F | 2,415 |

**Timing caveat.** Generation seconds vary with answer length and machine state. C (2,531 s) was measured in Phase 2B
on the same Mac and batch size.

## 2. Primary family: X − C on the no-overlap slice

Paired bootstrap, unit = dev question, 10,000 resamples. Holm correction over the four comparisons.

| | Diff | 95% CI | p | p (Holm) | Criterion 1 |
|---|---|---|---|---|---|
| D − C | +0.0027 | [−0.0018, 0.0073] | 0.242 | 0.242 | fail |
| E − C | +0.0072 | [0.0009, 0.0136] | 0.028 | 0.058 | fail |
| **F − C** | **+0.0101** | [0.0031, 0.0170] | 0.005 | **0.019** | pass |
| G − C | +0.0062 | [0.0011, 0.0116] | 0.019 | 0.058 | fail |

Overall X − C:
- D +0.0036 [−0.0002, 0.0074]
- E +0.0077 [0.0022, 0.0132]
- F +0.0097 [0.0041, 0.0153]
- G +0.0040 [−0.0003, 0.0083]

## 3. Controls for the strongest candidate (F)

| Comparison | Overall | no-overlap | none & semantic=clean |
|---|---|---|---|
| F − F-shuf | +0.0447 [0.0381, 0.0514] | **+0.0345 [0.0270, 0.0418]** | +0.0194 [0.0129, 0.0261] |
| F − F-mix4 | +0.0007 [−0.0037, 0.0051] | **+0.0043 [−0.0007, 0.0093]** | +0.0010 [−0.0035, 0.0056] |
| F-mix4 − C | +0.0090 [0.0035, 0.0144] | +0.0058 [−0.0008, 0.0123] | −0.0008 [−0.0069, 0.0052] |

**Reading**
- Relevant evidence matters: shuffling F's evidence costs 0.045.
- The 3rd and 4th dense neighbours do **not** add detectable value over the top 2. F-mix4 replaces them with irrelevant
  pairs and loses only +0.0043 on no-overlap, with a CI that includes 0.
- F-mix4 (overall 0.5531) behaves like E (0.5518) plus padding. F's advantage over E is not shown to come from
  relevance.

## 4. Decision (the frozen rule, applied as written)

| Criterion | F | E | G | D |
|---|---|---|---|---|
| 1. no-overlap gain, Holm p < 0.05 | **pass** (0.019) | fail (0.058) | fail (0.058) | fail |
| 2. overall lower bound > −0.005 | pass (+0.0041) | pass | pass | pass |
| 3. relevance: X − X-shuf > 0 | pass | n/a | n/a | n/a |
| 3. K=4 length control: X − X-mix4 > 0 | **fail** (lower bound −0.0007) | | | |
| 4. Bangla: fidelity ≥ C − 0.005, degenerate ≤ C + 1 pp | pass | pass | pass | pass |
| 5. cost ≤ 2× C (seconds; prompt tokens) | pass (1.05×; 1.88×) | pass | pass | pass (0.90×; 1.88×) |
| 6. human factuality non-inferiority (margin 0.10) | pending | | | |

**No candidate satisfies criteria 1–5. C is retained as the frozen system.**
- F is the best-scoring configuration on dev: +0.0097 overall, +0.0101 on no-overlap.
- Its K=4 gain cannot be attributed to relevance rather than prompt length, and its K=2 counterpart E does not survive
  the multiplicity correction.

## 5. Where the gains come from

This is summarised from GENERALIZATION_ANALYSIS.md.
- On the 974 no-overlap questions without a semantic answer twin in train, F − C = +0.0002 [−0.0061, 0.0067].
- On the 265 with a twin, F − C = +0.046.
- F's context contains a near-identical reference for 18.8% of dev rows, against C's 11.8%.
- Stronger retrieval finds more answer twins. It does not, on this evidence, improve generalisation to new questions.

## 6. Deviations and notes

- **No deviations from the pre-registered analysis.**
- **Post-hoc analyses**, labelled as such: `posthoc_ctxref.json` (X − C where neither context has the reference) and the
  per-category F − C values.
- **Reused outputs.** C and C-shuf were not regenerated; their prompts are byte-identical to Phase 2B, verified and
  tested (`tests/test_phase2c.py`).
- **Fresh blinded human sheet.** One was built for F vs C even though F was not selected, because F copies more (30.8%)
  and that needs a factual check before any later phase adopts dense retrieval.
  - 81 new dev questions: 3 exact, 25 near, 53 none (proportional; rounding gave 81).
  - None are shared with the Phase 2B sheet. Seed 2028.
  - Packages are in `results/phase2c/review/human/` (gitignored). **No human labels yet.**
- **Compute.**
  - About 3.6 h of Mac MPS generation (12,880 s over six runs), plus about 2 min scoring per run. Retriever diagnostics
    and encoding took about 10 min.
  - **0 Kaggle GPU-hours.** No paid API.
  - Memory guard: `PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0` and `LOW=0.8`. The first diagnostics attempt was rejected by
    PyTorch, because the low ratio must be ≤ the high ratio; it was rerun.
