# Statistical audit of Phase 2B, and the factuality validation status

The Phase 2B documents are left as written. This file corrects and qualifies them, and gives the status of human
validation.

## 0. Status

**No human labels exist.** Every factuality number in Phase 2B and Phase 2C was labelled by Claude, an LLM, and is
exploratory. No paper may claim validated factual superiority for any system until the human protocol
(`HUMAN_REVIEW_PROTOCOL.md`) has been completed.

| Item | State |
|---|---|
| Reviewer packages for the Phase 2B 60-item sheet | built: 240 rows; reviewer 2 has items 1-30 (120 rows: 9 exact, 9 near, 12 none). Gitignored, not sent to anyone. |
| Human reviewers recruited | **no.** The study owner has to find two native Bangla speakers. |
| Analysis script (human only; agreement; LLM-vs-human check) | `scripts/human_review_analysis.py` |
| Fresh blinded sheet, Phase 2C F vs C | built (81 new questions: 3 exact / 25 near / 53 none; reviewer 2 has items 1-30). F was not selected, but it copies more, so it needs checking. Gitignored. **No labels.** No LLM labels were made for this sheet. |

## 1. Correction: the 20/20/20 review sample is not the dev population

**Problem.** The Phase 2B review drew 20 questions from each overlap class. On dev those classes have shares
3.6% (exact), 30.6% (near) and 65.8% (none). Exact and near items are easier (copying helps), so the plain average of
all 60 items (Phase 2B RESULTS §4, "Score") **overstates** factual accuracy for every system, and most for B.

**Corrected estimates.** These are population-weighted means of the stratum means, with stratified bootstrap 95% CIs
(10,000 draws, resampling questions within each stratum), from `scripts/review_weighted.py`. The labels are still
**provisional Claude labels**.

| System | Unweighted (as reported in 2B) | **Population-weighted** | 95% CI | none stratum (n=20) |
|---|---|---|---|---|
| A (I1b) | 0.417 | **0.322** | [0.226, 0.424] | 0.25 [0.125, 0.375] |
| B (copy-nearest) | 0.692 | **0.566** | [0.437, 0.694] | 0.475 |
| C (I1b + TF-IDF K=2) | 0.667 | **0.563** | [0.453, 0.676] | 0.475 |
| D (RA-LoRA) | 0.592 | **0.483** | [0.376, 0.590] | 0.425 |

Weighted paired differences:
- C−A +0.241 [0.116, 0.374]
- B−C +0.003 [−0.089, 0.095]
- C−D +0.080 [−0.027, 0.194]

**What changes in the Phase 2B reading**
- The levels drop by about 0.10 for every system. Read at population weights, provisional accuracy is about 0.56 for
  C, not 0.67.
- The ranking and the C−A conclusion are unchanged, and C−A stays clear of 0. It is still an LLM-labelled result.
- "B ties C" stays a statement of *no detected difference*, not of equivalence. The interval [−0.09, +0.10] is far too
  wide for a non-inferiority claim at any useful margin.
- The none-stratum interval for each system spans about ±0.15 with n = 20. Any per-stratum claim is weak.
- The Phase 2B wording "Retrieval improves factual correctness, not just BERTScore" must be read as: *on provisional LLM
  labels*, C answers more questions correctly than A. This is unvalidated.

## 2. Qualification: the leakage audit was lexical only

Phase 2B removed exact and near overlaps by char TF-IDF (questions and answers, cosine ≥ 0.8). That cannot see
paraphrases. A dense audit with e5-base was added (`scripts/semantic_audit.py` → `results/phase2c/semantic_audit.json`).

**Calibration.** e5 cosines are anisotropic. Random pairs of train answers have median cosine 0.732 and 99th
percentile 0.834. Random pairs of train questions: median 0.828, 99th percentile 0.894.

| Finding | Value |
|---|---|
| none-slice dev **references** with a train answer at cos ≥ 0.95 ("semantic twin") | **265 of 1,239 (21.4%)** |
| none-slice dev references with a train answer at cos ≥ 0.90 | 48% |
| none-slice dev **questions** with a train question at cos ≥ 0.95 | 60% (exact: 100%, near: 95%) |
| Phase 2B RA-LoRA training contexts: (row, context) answer pairs at cos ≥ 0.90 / 0.95 | 7.4% / 0.97% of 27,818 |

**Consequences**
- The "no-overlap" slice means **no lexical overlap**. Part of it has semantically near-identical answers in train.
  Generalisation claims based on it must say so.
- Phase 2C therefore reports, as a pre-registered diagnostic, `none&semantic=clean` (974 questions) separately from
  `none&semantic=twin` (265).
- The Phase 2B phrase "leakage-safe training contexts" holds for lexical near-copies only. About 7% of D's training
  contexts carried an answer that is semantically close to the target. That could have taught partial copying; P3's
  negative result is not affected in direction.
- High question similarity on "none" is partly template sharing ("… কী?", "… কোথায় অবস্থিত?"). A cosine is not proof
  of a duplicate, and neither audit can *rule out* semantic leakage. Both bound it.

## 3. Qualification: no official leaderboard result

- C's dev-test score (0.5271) was computed locally with the organisers' scoring configuration (banglabert layer 9,
  bert-score 0.3.13). **It was not uploaded to EvalAI, and there is no official result or leaderboard position.**
- The submission file `submissions/devtest_p2b_C` exists locally (gitignored) and awaits owner approval.
- Phase 2C does not use dev-test at all.

## 4. Qualification: what the provisional labels can and cannot do

They can:
- find obvious problems (wrong country, degenerate output);
- give a direction for human review.

They cannot:
- validate factuality;
- serve as a reference for agreement;
- support a non-inferiority claim.

Once human labels exist, `human_review_analysis.py` reports LLM-vs-human agreement as a separate check on how far the
LLM labels can be trusted.
