# Phase 2C pre-registration: stronger retrieval, same generator

Written and committed **before any Phase 2C generation**. Settled before this commit:
- the retriever was chosen with train-only diagnostics;
- the dev contexts were built from questions only;
- the semantic audit was run;
- the analysis script `scripts/p2c_report.py` was written and dry-run, using only the existing Phase 2B systems.

Nothing in this file will be edited after results exist; deviations go into RETRIEVAL_RESULTS.md.
The Phase 2B pre-registration and results are unchanged.

## Question

Can stronger retrieval of culturally grounded Bangla examples improve QA generalization beyond lexical nearest-neighbor
retrieval?

## Conditions (all on the 1,883 dev questions)

Common settings:
- **Generator:** frozen I1b (TituLM-3B @ `ce14af7`, LoRA `checkpoints/m01_epoch1`, SHA-256 `ddc1b248…b3d2`). No weight
  changes and no fine-tuning.
- **Decoding:** greedy, `max_new_tokens` 160, answer-only 4-gram ban.
- **Run:** `scripts/local_generate.py` on Mac MPS, batch 16.
- **Scoring:** `src/evaluate.py` (official BERTScore F1, banglabert layer 9 @ `9ce791f`).

| Label | Condition | Evidence | Output |
|---|---|---|---|
| A | I1b, no evidence | none | `results/dev/m01_ansrep4` (existing) |
| B | copy-nearest control | answer of the TF-IDF nearest train question | `results/dev/knn1_train` (existing) |
| C | char TF-IDF, K=2 (frozen best) | `rag2c/tfidf`, top 2 | `results/phase2b/dev/C` (existing) |
| D | char TF-IDF, K=4 | `rag2c/tfidf`, top 4 | new |
| E | dense e5-base, K=2 | `rag2c/dense`, top 2 | new |
| F | dense e5-base, K=4 | `rag2c/dense`, top 4 | new |
| G | hybrid RRF(TF-IDF, dense), K=2 | `rag2c/hybrid`, top 2 | new |

**Why C is reused.** C's existing outputs are reused because its prompts are byte-identical. This was verified: every
`rag2` prompt from `data/rag2c/tfidf/dev.jsonl` equals the Phase 2B prompt, and the same holds for the shuffled file.

**Retriever settings,** frozen in `results/phase2c/retrieval/manifest.json` with SHA-256 of every context file:
- `intfloat/multilingual-e5-base` @ `d128750597153bb5987e10b1c3493a34e5a4502a`, mean pooling, "query: " / "passage: "
  prefixes, max 256 tokens.
- Passages are train question + answer; the query is the dev question only.
- RRF k=60 over each retriever's top 50.

There is one hybrid configuration and no tuning; the selection is in RETRIEVER_SELECTION.md.

## Controls

- **Shuffled evidence.** For the strongest new candidate X (highest none-slice F1 among D–G), X-shuf: every dev row gets
  the context of another dev row, using the Phase 2B derangement (seed 20261222).
- **Length-matched control.** If X uses K=4, also X-mix4: its own top-2 plus 2 pairs from the shuffled context. Same
  prompt length, half the relevance.
- C-shuf exists from Phase 2B.

## Fair-retrieval rules

1. The pool is train only (13,909 rows); dev and dev-test are never indexed.
2. Queries are the dev question only. `build_rag2c.py` drops the `answer` field before any ranking, and no dev or
   dev-test reference is used for ranking. The evaluation row cannot be retrieved because it is not in the pool.
3. Train-side exclusions apply only to the Phase 2B *training* contexts, which this phase does not change.
4. Committed for each method: retrieved IDs, ranks and scores (`results/phase2c/retrieval/*_dev_ranking.json`).
   Context texts stay gitignored as dataset text; their hashes are in the manifest.
5. **Dev-test is not used in Phase 2C.**

## Primary analysis

- **Metric and slice:** official BERTScore F1 on the frozen `overlap=none` dev slice (1,239 questions).
- **Family:** {D−C, E−C, F−C, G−C}.
- **Test:** paired bootstrap, unit = dev question, 10,000 resamples, seed 0; two-sided p; **Holm** correction over the
  four comparisons at α = 0.05.

## Secondary and diagnostic analyses (no confirmatory claims)

- **Slices:** overall; exact and near; region; category.
- **Context-reference slice:** the context contains a near-identical reference (TF-IDF ≥ 0.8; built from references,
  analysis only).
- **Semantic split of none:** `none&semantic=clean` vs `none&semantic=twin`. Twin means the reference has a train
  answer with e5 cosine ≥ 0.95, above the random-pair 99th percentile of 0.834. This split tests whether a gain on
  "none" only comes from semantic twins that the lexical flags miss.
- **Copying:** the share of answers that copy a context answer (TF-IDF ≥ 0.8).
- **Fluency and degeneracy:** script fidelity, and the degenerate-output share (fewer than 2 Bangla letters).
- **Cost:** prompt tokens (mean / p95) and generation seconds.

## Decision rule (frozen)

A candidate X in {D, E, F, G} is **preferred over C** only if all of the following hold.

1. **No-overlap gain.** X−C on `overlap=none` has diff > 0 and Holm-adjusted p < 0.05.
2. **No overall degradation.** The lower 95% bound of overall X−C is above −0.005.
3. **Relevance, not artefacts.**
   - X − X-shuf on `overlap=none` has a 95% CI above 0.
   - If X uses K=4: X − X-mix4 on `overlap=none` has a 95% CI above 0, and X-mix4 − C does not by itself satisfy
     criterion 1. Otherwise the gain is attributed to extra tokens, not relevance.
4. **Correct Bangla.** Script fidelity is at least C − 0.005, and the degenerate share is at most C + 0.01.
5. **Acceptable cost.** Generation seconds are at most 2 × C's (2 × 2,531 s, same Mac, batch 16), and mean prompt tokens
   are at most 2 × C's (129.4).
6. **No human factuality regression.**
   - A fresh blinded human review of X vs C uses `HUMAN_REVIEW_PROTOCOL.md` section 6: 80 new questions, proportional
     allocation.
   - Non-inferiority margin: the population-weighted human factual score of X − C must have its 95% CI lower bound above
     **−0.10**.
   - A non-significant difference is **not** evidence of non-inferiority.
   - Until human labels exist, criterion 6 is *pending*. X can be at most "provisionally preferred, human validation
     pending", and C stays the frozen system.

If several candidates pass 1–5, the one with the largest none-slice gain is preferred; ties go to the shorter prompt.
**If none pass, C is retained.**

## Hypotheses

- **H1.** E or F beats C on the none slice. Dense retrieval found more answer-similar evidence in train-only diagnostics.
- **H2.** D is not better than C. More lexical neighbours mostly add length.
- **H3.** Shuffled evidence for the best candidate is significantly worse than the candidate.

## Resources

- Mac only (MPS, `PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0`, `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8`).
- 0 Kaggle GPU-hours; no paid APIs; no fine-tuning.
- No EvalAI upload. RETECO is untouched.
