# Phase 2C scientific conclusions

## What can be claimed (dev, official BERTScore F1, one generator, greedy decoding)

1. **Dense retrieval scores higher than char TF-IDF retrieval for in-context evidence.**
   - multilingual-e5-base over train question + answer, K=4 (F), beats TF-IDF K=2 (C) on the lexical no-overlap slice:
     +0.0101 [0.0031, 0.0170], Holm p = 0.019.
   - Overall: +0.0097 [0.0041, 0.0153].
   - At K=2 (E) the gain is +0.0072, not significant after Holm (p = 0.058).
2. **The gain is not shown to come from more relevant evidence beyond the top 2.**
   - Replacing F's 3rd and 4th examples with irrelevant ones (F-mix4) costs only +0.0043 [−0.0007, 0.0093] on
     no-overlap.
   - Under the frozen decision rule this fails the relevance criterion. **C remains the frozen system.**
3. **Relevance as such matters a lot.** Shuffled evidence costs F 0.045 overall. Shuffled TF-IDF evidence (C-shuf) is
   *worse* than no evidence (A).
4. **The gain is found almost entirely on semantic answer twins.**
   - The lexical "no-overlap" slice contains 265 questions (21%) whose reference has a train answer at e5 cosine ≥ 0.95.
   - On the remaining 974, F − C = +0.0002 [−0.0061, 0.0067].
   - Where neither system's context contains a near-identical reference, every candidate is within [−0.005, +0.008]
     of C.
5. **Answer to the pre-registered question.** Stronger retrieval improves QA *scores* beyond lexical nearest-neighbour
   retrieval, mainly by retrieving more train answers that are semantically equivalent to the target. There is no
   evidence that it improves generalisation to questions without such twins. For those, the CIs bound the improvement
   below about +0.007 F1.
6. **Methodological result.**
   - A lexical overlap audit is not sufficient to define a generalisation slice for this dataset.
   - Population weighting changes provisional factuality levels by about 0.10, a correction to Phase 2B (see
     FACTUALITY_VALIDATION.md).

## What cannot be claimed

- **Any factual-accuracy or cultural-grounding advantage** for any system. No human labels exist, and F copies more
  (30.8% vs 18.5%), which could raise or lower factual accuracy.
- **Non-inferiority of any kind.**
- **Anything about dev-test or the leaderboard for D–G** (not run, by rule).
- **That dense retrieval cannot help generalisation in general.** Only one encoder and one generator were tested, with
  greedy decoding and K ∈ {2, 4}.

## Hypotheses

| | Pre-registered | Outcome |
|---|---|---|
| H1 | E or F beats C on the none slice | **partly supported.** F significant after Holm, E not. The gain sits on semantic twins. |
| H2 | D not better than C | **supported** (+0.0027 [−0.0018, 0.0073]) |
| H3 | shuffled evidence worse than the candidate | **supported** (F − F-shuf +0.0345 on none) |

## Standing of the systems

| | Role | Dev F1 | Dev-test F1 |
|---|---|---|---|
| C (I1b + TF-IDF K=2) | **frozen best defensible system** | 0.5441 | 0.5271 (local scorer; no official result) |
| F (I1b + e5 K=4) | best dev score; not selected (fails relevance control); human check pending | 0.5538 | not run |
