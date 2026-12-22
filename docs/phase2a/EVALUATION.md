# Evaluation: Subtask 2A-bn

All scores come from the organisers' unmodified scorer, wrapped by `src/evaluate.py`: BERTScore F1 with
`csebuetnlp/banglabert` at layer 9 and revision `9ce791f`, plus ROUGE-L. Script fidelity is the share of answers whose
letters are mostly Bangla script. Dev (1,883 items) was used for every decision. Dev-test (3,667 items) was scored
**once per frozen system**, after all decisions had been made. Nothing was trained on dev or dev-test. The blind test is
not released.

## Main table

| System | Evaluation split | BERTScore F1 | ROUGE-L | Script fidelity | Status |
|---|---|---|---|---|---|
| Organisers' mT5-base, 5 epochs (reported in the official README) | dev-test | 0.5081 | 0.1738 | not published | organiser-reported, not run by us |
| B01: official mT5 recipe, 1 of 5 epochs | dev | 0.5027 | 0.1735 | 0.9995 | partial reproduction |
| B01 | dev-test | 0.4903 | 0.1642 | 0.9997 | partial reproduction |
| kNN-1: copy the nearest train answer | dev | 0.5209 | 0.2096 | 0.9920 | diagnostic control, not a submission |
| kNN-1 | dev-test | 0.5232 | 0.2176 | 0.9896 | diagnostic control, not a submission |
| M01: TituLM-3B LoRA, greedy | dev | 0.5040 | 0.1630 | 0.9915 | superseded |
| M01 | dev-test | 0.4867 | 0.1500 | 0.9921 | superseded |
| I1a: M01 + HF `no_repeat_ngram_size=4` | dev | 0.5063 | 0.1614 | 0.9904 | rejected (corrupts words) |
| **I1b: M01 + answer-only 4-gram ban** | dev | **0.5126** | 0.1701 | 0.9910 | **final Phase 2A system** |
| **I1b** | dev-test | **0.4948** | 0.1565 | 0.9918 | **final Phase 2A system** |

The leaderboard (read 2026-12-22) had 16 entries: top 0.5837, median 0.562. **We have submitted nothing**, so no row in this
table is a leaderboard score.

## Paired bootstrap (2,000 resamples, 95% CI of the mean per-item F1 difference)

| Comparison | Split | Slice | Difference | 95% CI | Significant |
|---|---|---|---|---|---|
| M01 vs B01 | dev | all | +0.0013 | [-0.0046, 0.0068] | no |
| M01 vs B01 | dev-test | all | -0.0037 | [-0.0074, 0.0005] | no |
| I1a vs M01 | dev | all | +0.0023 | [-0.0001, 0.0047] | no |
| I1b vs M01 | dev | all | +0.0086 | [0.0072, 0.0101] | yes |
| I1b vs M01 | dev | no overlap | +0.0079 | [0.0063, 0.0097] | yes |
| I1b vs M01 | dev-test | all | +0.0081 | [0.0071, 0.0092] | yes |
| I1b vs M01 | dev-test | no overlap | +0.0093 | [0.0079, 0.0106] | yes |
| I1b vs B01 | dev-test | all | +0.0044 | [0.0008, 0.0085] | yes (small) |
| I1b vs B01 | dev-test | no overlap | +0.0060 | [0.0016, 0.0104] | yes (small) |
| I1b vs kNN-1 | dev-test | all | -0.0284 | [-0.0346, -0.0222] | yes, kNN-1 better |
| I1b vs kNN-1 | dev-test | near overlap | -0.0739 | [-0.0857, -0.0626] | yes, kNN-1 better |
| I1b vs kNN-1 | dev-test | no overlap | +0.0045 | [-0.0026, 0.0108] | no |

On dev, M01 vs kNN-1 was -0.0169 overall, -0.074 on near-overlap items and +0.0174 on no-overlap items, all significant.

## Slices on dev-test (BERTScore F1)

Train-overlap classes come from `scripts/audit_data.py`, using character TF-IDF over questions: exact (123 items),
near, meaning similarity of at least 0.8 (1,217 items), and none (2,327 items).

| System | exact | near | none | bd | in |
|---|---|---|---|---|---|
| B01 | 0.5114 | 0.5005 | 0.4839 | 0.4862 | 0.4933 |
| M01 | 0.5023 | 0.4967 | 0.4806 | 0.4882 | 0.4856 |
| I1b | 0.5123 | 0.5024 | 0.4899 | 0.4957 | 0.4941 |
| kNN-1 | 0.7136 | 0.5763 | 0.4853 | | |

## Failure flags on dev-test (from `src/analyze.py`)

| | B01 | M01 | I1b |
|---|---|---|---|
| Mean answer words (references: 29.2) | 7.6 | 15.6 | 11.7 |
| Much shorter than reference | 60.3% | 46.0% | 46.3% |
| Repetition loop | 0% | 8.9% | **0%** |
| Ends mid-sentence | 2.5% | 34.4% | 27.0% |
| Mostly restates the question | 28.2% | 6.3% | 5.9% |
| Same answer generated 5 or more times | 0% | 6.7% | 6.7% |
| Number in reference matched | 6.5% | 14.9% | 14.9% |

"Ends mid-sentence" means the answer has no sentence-final punctuation. We did not measure separately how often this was caused by the 160-token cap.

## Cost and latency

| Step | Hardware | Time |
|---|---|---|
| M01 training, 1 epoch | 2x T4 DDP | 743 s |
| M01 dev decoding, 1,883 items | 2x T4 | 225 s |
| Dev decoding, I1a / I1b | Mac M3 Pro (MPS, fp16) | 1,126 s / 1,019 s |
| Dev-test decoding, M01 / I1b | Mac M3 Pro | 2,366 s / 1,875 s |
| BERTScore over 3,667 items | Mac MPS | about 2-3 min |

## Reading the results

1. **The decoding fix is the only significant improvement, and it replicates.** I1b gains about +0.008 over M01 on both
   splits, including items with no train overlap.
2. **The LLM barely beats a 1-epoch mT5.** It is tied on dev and +0.0044 on dev-test (significant only after the fix).
   Measured by this metric, one LoRA epoch of a 3B model has not been a large step.
3. **Copying train answers beats every model we trained**, entirely through overlap items. Any leaderboard comparison
   must be read with this in mind (see SCIENTIFIC_FINDINGS.md F1).
4. **Dev-test scores are about 0.015-0.02 below dev for every system**, including mT5. Dev-test references are longer:
   29.2 words on average against 26.4 on dev.

## Submission readiness

`scripts/make_submission.py` built `submissions/devtest_m01_ansrep4/task.jsonl` and `task.zip` from I1b's dev-test
answers. The folder is gitignored. Checks: the official `check_format` PASSED; 3,667 rows, matching the questions; no
missing, extra or duplicate ids; one model name; no empty answers. 30 answers (0.8%) fail our Bangla-script check and
were left as generated. The file was **not uploaded** to EvalAI. The blind-test file will be built the same way when it is
released.
