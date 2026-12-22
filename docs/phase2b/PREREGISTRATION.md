# Phase 2B pre-registration

Written and committed on 2026-12-22, **before** any Phase 2B system was run on dev. The git history shows the order.
Nothing in this file may change after results are seen. Any later deviation is listed in RESULTS.md as a deviation.

## Question

Under what conditions does retrieving Bangla training QA pairs improve answers, and when does it only exploit train/dev
overlap? This is a hypothesis to test, not a conclusion.

## Fixed configuration (no tuning on dev)

- **Retriever:** char 3-5-gram TF-IDF on normalised questions, as in the Phase 2A kNN-1 control. Pool: train only.
  K = 3 or 2 (see the compute rule below). Each retrieved answer is cut to 40 words. The most similar pair is placed
  last, next to the question.
- **Leakage-safe training contexts** (`scripts/build_rag.py`). Excluded: the row itself, any row with the same
  normalised question, and any row whose answer has TF-IDF cosine of at least 0.8 with the target answer. Audit: 0% of
  train contexts contain a near-identical answer; 13.0% of dev contexts do (this is the overlap a model can exploit).
- **Model D:** TituLM-3B v2.0 + LoRA. Same recipe as M01 (r16, lr 2e-4 cosine, effective batch 32, 1 epoch, seed 42,
  fp16 with fp32 LoRA, DDP on 2x T4). Prompt = K retrieved QA pairs + the question; max length 384 tokens.
- **Decoding for all systems:** greedy, up to 160 new tokens, the answer-only 4-gram ban (as in I1b).
- **Compute rule for K** (decided on cost alone, before any dev result). Projected charge for one epoch = pilot
  seconds per step x 434 steps x 2 GPUs, plus 0.15 h setup.
  - Projected charge with K = 3 at most 1.3 h: K = 3.
  - Otherwise: K = 2.
  - Projected charge with K = 2 above 1.5 h: stop and ask for more compute.
  System C uses the same K.

## Systems, all on the same 1,883 dev items

| | System |
|---|---|
| A | I1b (frozen Phase 2A final system) |
| B | Copy the nearest train answer (kNN-1) |
| C | I1b's adapter with the K retrieved pairs in its prompt, no further training |
| D | Retrieval-augmented LoRA (new training) |
| E | D with no retrieved context (plain prompt): ablation |
| F | D with the context of a different, random dev question (shuffled-context control) |
| C-shuf | C with shuffled context (exploratory, if Mac time allows) |

## Criteria (paired bootstrap, 2,000 resamples, 95% percentile CI of the mean per-item F1 difference)

Slices are the Phase 2A overlap classes: exact (67), near (577) and none (1,239).

- **P1, score.** D - A > 0 overall (CI above 0).
- **P2, generalisation.** D - A > 0 on the *none* slice. If P1 holds without P2, the gain is reported as coming from
  overlap, not as better generalisation.
- **P3, attribution to fine-tuning.** D - C > 0 overall **and** on *none*. If this fails, any gain is attributed to
  retrieval prompting, not to retrieval-augmented fine-tuning.
- **P4, evidence use.** D - F > 0 and D - E > 0 overall. If D - F fails, D is not using the content of its evidence.
- **P5, copy control.** D - B is reported per slice. This is descriptive; there is no pass/fail.
- **Factuality (provisional).** A blind, randomised review of 60 dev questions (20 per overlap class) compares A, B and
  D (or C, if C is the selected system). Claude's labels are marked provisional until a person checks them. The
  BERTScore criteria above are not evidence of factual correctness.

## Dev-test

Exactly one new dev-test evaluation. It goes to whichever of C and D has the higher dev F1, **provided it passes P1**
against A. If neither passes P1, there is no new dev-test evaluation and A stays the final system. Dev-test is not used
for any choice.

## Budget

Up to 2.0 additional Kaggle GPU-hours. Kaggle quota at the start was 13.64 h used of 30. The account is shared with
another project, so BLP usage is measured per kernel (runtime x 2 GPUs) and cross-checked with the quota where possible.
Order: a pilot (25 steps, memory and speed), then one full epoch. If the run cannot finish within the budget, it stops at
a resumable checkpoint, and that run is reported as incomplete.
