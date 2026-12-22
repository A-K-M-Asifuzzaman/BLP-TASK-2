# Recommendation for Phase 2D

## The gap

- **Dev-test.** C scores 0.5271 locally. The public development leaderboard top was 0.5837 when read on 2026-12-22:
  a gap of about **0.057**. Neither number is an official result of ours, and nothing has been uploaded.
- **Dev.** The best Phase 2C configuration (F) is 0.0097 above C. Even if all of that carried over to dev-test, the gap
  would stay about 0.047.
- **Where the headroom is.** Retrieval-side changes buy about 0.01. The remaining gap is about the generator: answer
  length and recall, BERTScore recall 0.51 against precision 0.61, and answers of about 13 words against 26-word
  references.

## Recommended next experiment (one, in order of priority)

**First: human factuality validation.** It needs no compute; it needs the owner to recruit native Bangla reviewers.
- Phase 2B sheet: 60 questions × 4 systems.
- Phase 2C sheet: 81 questions, F vs C, with a `copied_wrong_answer` field.
- Without it, no factual claim can be made and the Phase 2B and 2C conclusions stay metric-only.

**Then the experiment: answer-length / recall calibration of the frozen C system, inference-only.**
- **Hypothesis.** C's answers are half the reference length, and recall lags precision by 0.10. The largest available
  gain is in completeness, not evidence.
- **Conditions,** all on dev only:
  - C as is;
  - C with a minimum-new-tokens floor, two values fixed in advance (e.g. 24 and 40);
  - C with length-penalised beam search (beam 4, one length penalty fixed in advance).
- **Primary:** no-overlap F1, and the semantic-clean no-overlap F1 (the honest generalisation slice from Phase 2C).
  Holm over the conditions.
- **Guards:** script fidelity, degenerate share, repetition rate, and a human check that longer answers do not add
  unsupported claims.
- **Cost:** Mac MPS only, roughly 1-3 h of generation. Beam search is about 2-4× slower than greedy, so it needs a
  pilot on 200 questions first. 0 Kaggle GPU-hours.

## Not recommended now

- **More retrieval tuning** (other encoders, K, rerankers). Phase 2C shows the lift is mostly twin-finding. Further
  tuning would optimise copying, not grounding.
- **Retrieval-aware fine-tuning again.** Phase 2B's D failed P3. Any retry needs a dense-deduplicated training context
  set, because 7.4% of its contexts were semantic near-copies. It also needs GPU approval.
- **Dev-test or EvalAI runs** for any Phase 2C configuration. Not needed and not authorised. If the owner wants an
  official number for C, the existing `submissions/devtest_p2b_C` can be uploaded with approval.

## Compute request

**None for Phase 2D as recommended: 0 Kaggle GPU-hours.** A later fine-tuning phase would need a new approval. The
primary account has 2.81 h left; the second account's use needs explicit per-experiment authorisation.
