# Phase 2B recommendation: one experiment

## Recommended: a train-overlap-aware retrieval control and retrieval-augmented LoRA, evaluated by overlap slice

**Why this one.** It follows from the largest effect we measured, not from speculation.

- On dev questions that have an exact or lexically near train question (34% of dev, 37% of dev-test), copying the nearest
  train answer beats M01 by **0.074 BERTScore F1** (95% CI [0.056, 0.093]).
- On the other 66% the order flips: M01 is better by 0.017.
- The same pattern holds on dev-test: copying scores 0.5232 against 0.4948 for the final system (I1b), and wins by 0.074
  on near-overlap items.
- M01 itself barely benefits from overlap: one LoRA epoch does not recall train answers.
- The top public leaderboard entries have ROUGE-2 and BLEU 3-4x ours at similar BERTScore precision, a pattern consistent
  with recalling or copying references. This is a hypothesis, not established.

**What to build.** Give the fine-tuned model the top-k (k = 3) train QA pairs found by the same character TF-IDF retriever,
in the prompt, and fine-tune it on that format.

- During training, retrieve **leave-one-out**: never the row itself, and never another row with the same normalised
  question. Otherwise the model learns to copy the answer to its own question.
- At inference, retrieve from train only. Dev and dev-test are never retrieval sources, and dev-test is never used for anything
  but the final run.

**Controls, all on dev.**

1. Copy-nearest-train (exists: 0.5209).
2. I1b, the final Phase 2A system (exists: 0.5126), with the same answer-only n-gram ban applied to the new model.
3. The retrieval-augmented model.
4. The retrieval-augmented model with retrieval switched off at test time, to measure dependence on retrieval.

Report everything for exact, near and none overlap separately. The success criterion must be stated **on the "none" slice
and overall**: a gain confined to the overlap slices only shows that copying works. The blind test is newly written and may
overlap with train less than dev does.

**Compliance.** Train answers are training data and allowed for 2A; the system stays monolingual. This needs no external
evidence, so the brief's separate plan for external-evidence RAG does not apply. The paper must describe it.

**Cost.** About 1.5-2 GPU-h at the measured 2x charge of a 2xT4 session: one DDP epoch (prompts about 4x longer, so about
25-35 min) plus decoding. Dev experiments can then run locally on the Mac. **This needs your approval: Phase 2A's 3-h budget is
used up.**

## Considered and ranked lower

- **More epochs or a larger LoRA.** Train loss flattened after about 100 updates; there was no time to test a second
  epoch on dev. Cheap, but likely small.
- **Length calibration** (target answer length near the reference distribution). It would raise BERTScore recall, but
  the error analysis shows many short answers are correct. This would fit the metric rather than improve quality, so it is
  not a research contribution.
- **Region-aware prompts.** There is no regional gap to close: bd 0.5038 against in 0.5042 on dev.
- **Factuality.** About 55% of sampled answers are wrong (by Claude's labels, which still need a human check). This is the
  most important *quality* problem. The metric hardly sees it, though, so it belongs in the paper's analysis rather than in
  the one experiment chosen to move the leaderboard.
