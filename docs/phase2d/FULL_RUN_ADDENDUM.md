# Phase 2D full run: addendum

Written on 2026-12-26, after the pilot and **before the full run was launched**. `PREREGISTRATION.md`, the conditions, the pinned
code, `scripts/p2d_report.py` and the decision rule are unchanged. Nothing here can change which decoding is selected. No pilot
score was opened before writing this.

## Why it exists

In the pilot, 27% of M24 and 54% of M46 answers were shorter than the minimum they were generated with (`PILOT_RESULT.md`).
The minimum applies to the raw generation; the frozen clean-up step then removes any new "question:" line. This is a
**treatment-compliance limitation**: the condition was applied to every question, but the final answer did not always become longer.

## How the results are read

- **Confirmatory:** only the four registered comparisons (M24, M46, B4, B4L2 against C0) on the 974 clean questions, with **all assigned
  questions**, whatever length their answers reached (intention to treat), and the frozen five-part rule.
- **Registered, descriptive:** other slices, precision and recall, answer quality, hardware parity, cost.
- **Added, descriptive** (`scripts/p2d_compliance.py`): final answer lengths; share of answers with at least 24 and 46 tokens; length
  change against C0; for questions whose C0 answer was below the minimum, how many reached it, stayed identical, or changed
  without reaching it; standardized paired effect.
- **Exploratory, no hypothesis test claimed:** F1 difference for questions whose C0 answer was below the minimum, and for the rest.
  This split uses only the C0 answer, so the paired comparison is fair, but it is not registered.
- **Not causal:** F1 difference for answers that reached the minimum against those that did not. That split depends on the outcome
  of the treatment. It is reported only to describe the data.

A null result for M24 or M46 would mean that *this way* of asking for longer answers did not help, not that longer answers
cannot help. A gain would be a gain in BERTScore; whether the answers are true has not been checked.

## Execution

- One run, launched only after the other project has released the GPU. Kaggle ends the session after 3 hours, which is 6 GPU-hours
  (the approved ceiling) at the highest charging rate seen so far. No automatic retry.
- The raw text before clean-up is not saved by the pinned code, and that code is not changed. The cause of short answers can
  therefore be inferred, but not counted.
- Decoding is deterministic (greedy and beam search, no sampling). The analysis uses seed 0.
- Answers, token counts, run metadata, aggregate results and checksums are published. Per-question scores and `E0.jsonl` (contains
  the development questions) stay out of the repository.
