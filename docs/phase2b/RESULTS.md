# Phase 2B results: retrieval of Bangla training QA pairs

**Question.** Under what conditions does retrieving culturally grounded training examples improve answer accuracy, and when
does it only exploit dataset overlap?

**Pre-registration.** `docs/phase2b/PREREGISTRATION.md`, commit `4f519db`, made before any Phase 2B result. Deviations
are listed at the end. Every number below is measured in this repository (`experiments/registry.jsonl`,
`results/phase2b/`).

## 1. Systems and dev results (1,883 items, official scorer)

| | System | BERTScore F1 | P | R | ROUGE-L | Script fidelity | Mean words |
|---|---|---|---|---|---|---|---|
| A | I1b (frozen Phase 2A system) | 0.5126 | 0.583 | 0.470 | 0.170 | 0.991 | 12.3 |
| B | Copy the nearest train answer | 0.5209 | 0.524 | 0.535 | 0.210 | 0.992 | 27.6 |
| **C** | **I1b + 2 retrieved train QA pairs in the prompt (no training)** | **0.5441** | 0.605 | 0.509 | 0.220 | 0.990 | 13.3 |
| D | Retrieval-augmented LoRA (leakage-safe training, K=2) | 0.5398 | 0.601 | 0.505 | 0.216 | 0.994 | 14.2 |
| E | D without context (ablation) | 0.5139 | 0.570 | 0.481 | 0.174 | 0.996 | 16.3 |
| F | D with the context of a random other question | 0.5194 | 0.577 | 0.486 | 0.178 | 0.995 | 14.7 |
| C-shuf | I1b with shuffled context (exploratory) | 0.5101 | 0.582 | 0.467 | 0.169 | 0.994 | 11.1 |

All systems use greedy decoding, up to 160 new tokens, and the answer-only 4-gram ban.

## 2. Pre-registered tests (paired bootstrap, 2,000 resamples, 95% CI)

| Test | Pair | All | Exact (67) | Near (577) | **None (1,239)** | Verdict |
|---|---|---|---|---|---|---|
| P1 score | D - A | +0.0272 [0.0217, 0.0327] | +0.106 | +0.038 | +0.0180 [0.012, 0.024] | **pass** |
| P2 generalisation | D - A on none | | | | +0.0180 [0.012, 0.024] | **pass** |
| P3 fine-tuning | D - C | -0.0043 [-0.0092, 0.0011] | -0.016 | -0.008 | -0.0021 [-0.0078, 0.0031] | **fail** |
| P4 evidence use | D - F | +0.0204 [0.0151, 0.0255] | +0.100 | +0.032 | +0.0105 [0.0049, 0.0163] | **pass** |
| P4 evidence use | D - E | +0.0260 [0.0204, 0.0317] | +0.086 | +0.038 | +0.0169 [0.0108, 0.0233] | **pass** |
| P5 copy control | D - B | +0.0189 [0.0115, 0.0267] | -0.049 | -0.026 | +0.0433 [0.0351, 0.0516] | descriptive |

**Exploratory comparisons (not pre-registered as criteria)**

| Pair | All | None | Reading |
|---|---|---|---|
| C - A | +0.0315 [0.0257, 0.0374] | +0.0201 [0.0138, 0.0267] | retrieval prompting alone gives the whole gain |
| C - C-shuf | +0.0340 [0.0279, 0.0403] | +0.0225 [0.0158, 0.0291] | the gain needs *relevant* evidence |
| C-shuf - A | -0.0025 [-0.0068, 0.0020] | -0.0024 | few-shot format alone gives nothing |
| E - A | +0.0013 [-0.0030, 0.0053] | +0.0011 | retrieval training did not change the model's closed-book ability |
| F - E | +0.0056 [0.0020, 0.0091] | +0.0064 | D, trained only with context, does slightly better with any context |
| C - B | +0.0232 [0.0162, 0.0308] | +0.0454 | C beats copying overall; copying wins on exact (-0.033) and near (-0.018) |

**Conclusions**

- **Retrieval helps,** and not only on overlap items. The gain on items with no close train question is about +0.02 F1,
  smaller than the +0.11 on exact-overlap items. On no-overlap items the retrieved pairs are related questions, not
  duplicates, and the gain still needs them to be relevant (C vs C-shuf).
- **Retrieval-augmented fine-tuning adds nothing measurable** over putting the same pairs into the prompt of the existing
  model (P3 fails). By the pre-registered rule, the gain is attributed to retrieval prompting, not to fine-tuning.

## 3. Where the gain comes from (exploratory; slices built from references, for analysis only)

**Does the context contain a near-identical reference?** True for 222 dev items (11.8%), where the max answer cosine
between context and reference is at least 0.8.

| Slice | A | B | C | D |
|---|---|---|---|---|
| Context contains the reference (222) | 0.538 | 0.825 | 0.670 | 0.637 |
| Context lacks the reference (1,661) | 0.509 | 0.480 | 0.527 | 0.527 |

On the "lacks" slice, C - A = +0.0181 [0.0125, 0.0238] and D - A = +0.0177 [0.0125, 0.0229].

**How often each system copies** (answer cosine with a retrieved answer of at least 0.8):

| | A | C | D |
|---|---|---|---|
| Overall | 2.2% | 18.5% | 14.0% |
| When the context has the reference | 6.3% | 39.2% | 32.4% |

Copying is selective but far from complete: C copies only 39% of the time even when the answer is in its context. B, by
construction, copies always.

## 4. Factual quality: blind review, PROVISIONAL

**Setup** (`docs/phase2b/REVIEW_RUBRIC.md`).
- 60 dev questions, 20 per overlap class, each with the answers of A, B, C and D in random order.
- Labelled blind against the rubric by **Claude: provisional, not yet checked by a person.**
- The reviewer saw the (possibly noisy) reference. That can favour answers that resemble it, which is mostly B.
- Score: correct 1, partial 0.5, otherwise 0.

| | A | B | C | D |
|---|---|---|---|---|
| Correct / partial / incorrect / unsupported | 14 / 22 / 24 / 0 | 35 / 13 / 12 / 0 | 28 / 24 / 7 / 1 | 22 / 27 / 11 / 0 |
| Score | 0.42 | **0.69** | 0.67 | 0.59 |
| Score on exact / near / none (20 each) | 0.55 / 0.45 / 0.25 | 0.88 / 0.73 / 0.48 | 0.80 / 0.73 / 0.48 | 0.78 / 0.58 / 0.43 |
| Culturally inappropriate | 1 | 5 | 1 | 1 |
| Language: mean (1-3) / broken | 2.82 / 1 | 2.85 / 0 | 2.73 / 6 | 2.75 / 2 |

**Paired differences** (item bootstrap):
- C - A: +0.25 [0.15, 0.35]; on none +0.23 [0.05, 0.43].
- D - A: +0.18 [0.08, 0.27].
- B - C: +0.03 [-0.06, 0.11].
- C - D: +0.08 [-0.02, 0.17].

**Reading (provisional)**
- **Retrieval improves factual correctness, not just BERTScore.** C's gain over A is large and holds on no-overlap items.
- **BERTScore and factuality disagree on the copy baseline.** On no-overlap items B has the *lowest* BERTScore of the
  four (0.483), yet it ties C on factual score. Copied answers are human-written and often answer a closely related
  question correctly. BERTScore penalises their length and wording, not their content.
- **C's weakness is language:** 6 of 60 answers degenerate into run-on lists. B's weakness is context: it more often
  answers for the wrong country or entity.
- With 20 items per class the per-class intervals are wide. These numbers need the human check before any paper claim.

## 5. Dev-test (single evaluation of the frozen selection)

**Selection rule:** the higher dev F1 of C and D, provided it passes P1. That is C (dev 0.5441). The decision was
committed in `e065b3e` before any dev-test generation.

Generation: 3,504 s on the Mac, batch 16. Scored once.

| System | Dev-test BERTScore F1 | ROUGE-L | Script fidelity | Exact (123) | Near (1,217) | None (2,327) |
|---|---|---|---|---|---|---|
| Organisers' mT5-base (reported in the official README; not run by us) | 0.5081 | 0.1738 | n/a | | | |
| A: I1b (Phase 2A) | 0.4948 | 0.1565 | 0.9918 | 0.512 | 0.502 | 0.490 |
| B: copy nearest train answer (control) | 0.5232 | 0.2176 | 0.9896 | 0.714 | 0.576 | 0.485 |
| **C: I1b + retrieved pairs** | **0.5271** | 0.2051 | 0.9905 | 0.632 | 0.548 | 0.511 |

Paired comparisons:
- **C - A:** +0.0323 [0.0280, 0.0365]. Exact +0.120, near +0.046, **none +0.0207 [0.0158, 0.0257]**. Replicates the dev
  result (+0.0315; none +0.0201).
- **C - B:** +0.0039 [-0.0015, 0.0090], not significant. Exact -0.081, near -0.028, none **+0.0252 [0.0195, 0.0312]**.

On dev-test, C ties the copy control overall: it loses where train holds the answer and wins where it does not. Against
the organisers' reported baseline the difference is +0.019. That is not a paired test (we do not have their outputs).
The public development leaderboard top (0.5837, read 2026-12-22) remains well above C. **Nothing was uploaded to EvalAI.**

## 6. Deviations from the pre-registration

1. **Train contexts shipped as indices.** Contexts rebuilt on Kaggle were not byte-identical to the audited local build
   (different library versions break near-ties differently). They were shipped as row indices, and the kernel asserted
   the audited SHA-256. Done after the pilot, before training. It changes no criterion.
2. **Batch size for C.** C's first dev run at batch 48 stalled in Mac GPU memory and was stopped. All
   retrieval-prompt runs used batch 16. Decoding is greedy, so batch size only changes padding.
3. **Dev-loss pass dropped** from the full training run, to save GPU time. It was not a pre-registered metric.
4. **The review covers A, B, C *and* D.** The pre-registration named three systems; D was added for the P3 question.
5. **Quota measurement.** Another project's kernel started in the same minute as D-train, so the measured 1.20 GPU-h is
   an upper bound.

## 7. Negative results

- **Retrieval-augmented fine-tuning (D)** cost 1.20 GPU-h and gave no score gain over prompting the existing model
  (P3 failed). On the provisional factuality review it was, if anything, worse than C (-0.08, CI includes 0).
- **The pilot's K=3 configuration** did not fit the budget at micro-batch 4 (out of memory) and was projected at
  1.64 GPU-h, so it was not run. Whether K=3 helps is untested.
- **D with no context (E)** is no better than A. Training on the retrieval format did not improve closed-book answering.
