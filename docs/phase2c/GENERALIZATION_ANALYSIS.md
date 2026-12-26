# Does stronger retrieval generalise, or does it find more answer twins?

**Short answer:** it finds more answer twins. Dense retrieval (F, and less so E and G) beats char TF-IDF (C) on the
lexical no-overlap slice. The whole gain sits on questions whose reference has a semantic twin among the train answers,
and on rows where the retrieved context contains a near-identical reference. On questions without such twins, no
candidate differs from C. The 95% CIs bound any gain there below +0.008 F1.

All numbers are official BERTScore F1 on dev; the source is `results/phase2c/report_dev.json`.

## 1. Pre-registered semantic split of the no-overlap slice

"Twin" means the dev reference has a train answer at e5 cosine ≥ 0.95. Random answer pairs reach 0.834 at the 99th
percentile. This split was defined in the pre-registration before any generation.

| Slice | n | A | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| overlap=none | 1,239 | 0.5085 | 0.5286 | 0.5313 | 0.5359 | **0.5387** | 0.5348 |
| none & semantic=clean | 974 | 0.4994 | 0.5166 | 0.5174 | 0.5169 | 0.5168 | 0.5182 |
| none & semantic=twin | 265 | 0.5419 | 0.5728 | 0.5823 | 0.6057 | **0.6190** | 0.5958 |

X − C differences (paired bootstrap, 95% CI):

| | none (primary) | none & clean | none & twin |
|---|---|---|---|
| D − C | +0.0027 [−0.0018, 0.0073] | +0.0008 [−0.0032, 0.0049] | +0.0095 [−0.0052, 0.0245] |
| E − C | +0.0072 [0.0009, 0.0136] | +0.0003 [−0.0059, 0.0064] | +0.0329 [0.0150, 0.0512] |
| F − C | +0.0101 [0.0031, 0.0170] | +0.0002 [−0.0061, 0.0067] | +0.0463 [0.0245, 0.0674] |
| G − C | +0.0062 [0.0011, 0.0115] | +0.0016 [−0.0035, 0.0067] | +0.0230 [0.0077, 0.0388] |

The clean subset is 79% of the no-overlap slice. Over it, F − C is +0.0002. All of F's primary gain comes from 265 twin
questions, where F gains +0.046.

## 2. Context containing the reference (post-hoc, analysis only)

"has_ref" means one of the K retrieved train answers has char TF-IDF cosine ≥ 0.8 with the dev reference.

| | C | D | E | F | G |
|---|---|---|---|---|---|
| share of dev rows whose context has the reference | 11.8% | 14.7% | 14.6% | **18.8%** | 14.8% |
| share of answers copying a context answer (cos ≥ 0.8) | 18.5% | 23.6% | 23.3% | **30.8%** | 22.8% |

X − C on rows where **neither** X's nor C's context has the reference (`results/phase2c/posthoc_ctxref.json`;
post-hoc):

| | all such rows | of those, overlap=none |
|---|---|---|
| D − C | +0.0008 [−0.0026, 0.0042] (n=1,606) | +0.0010 [−0.0031, 0.0052] (n=1,132) |
| E − C | +0.0030 [−0.0020, 0.0079] (n=1,559) | +0.0023 [−0.0036, 0.0082] (n=1,089) |
| F − C | +0.0019 [−0.0032, 0.0071] (n=1,517) | +0.0015 [−0.0048, 0.0079] (n=1,073) |
| G − C | +0.0005 [−0.0035, 0.0044] (n=1,593) | +0.0029 [−0.0020, 0.0078] (n=1,113) |

## 3. Interpretation

1. **Dense retrieval is a better *finder* of answer twins.** The e5 index includes train answers, and it reaches
   semantically equivalent questions that char n-grams miss. F's context contains the reference for 18.8% of dev rows,
   against C's 11.8%. More of F's answers copy the context, and copying a correct twin scores well.
2. **Retrieving twins is legitimate:** train is the allowed corpus, and nothing from dev reached the index. It is,
   however, the same mechanism that made C beat A in Phase 2B, now with a larger reach. It is **not** evidence that the
   generator answers *new* cultural questions better.
3. **On questions without twins, every candidate is about C,** and C is itself only +0.017 over A on the clean slice.
   Lexical or dense, 2 or 4 examples: what the examples add there is mostly answer format and length priming. The
   shuffled controls separate the two (RETRIEVAL_RESULTS.md).
4. **The lexical no-overlap slice is not a clean generalisation test.** A fifth of it has semantic answer twins. Future
   claims of "generalisation" should use `none&semantic=clean`, or a stricter dense-deduplicated split.

## 4. Region and category (secondary; no multiplicity correction; descriptive)

- **Region.**
  - Bangladesh (n=953): C 0.5453, F 0.5607 (+0.015).
  - India / West Bengal (n=930): C 0.5429, F 0.5468 (+0.004).
  - The dense gain is larger for Bangladesh questions.
- **Category.**
  - Largest F − C gains: geography (+0.040), food & drinks (+0.021), tradition (+0.025), cloths (+0.025), sports (+0.018).
  - F is below C on animals (−0.015), events (−0.007), names (−0.003) and weather (−0.001).
  - Categories have 54–166 questions each. These are descriptive only.

## 5. What this does not show

- **Circularity caveat (added 2026-12-22, after review).** The semantic twin/clean split uses e5-base, the same encoder
  as the dense retriever. Rows where e5 finds a very similar train answer are therefore also rows where e5 retrieval is
  likely to do well, so the split may favour locating the dense gain on twins. Section 2 is the independent check: it
  uses char TF-IDF, not e5, and points the same way, but it is post-hoc. The conclusion rests on both together.

- Nothing here is about factual correctness. BERTScore rewards copying a twin, including a twin with a noisy answer. The
  factuality of F vs C needs the human review (FACTUALITY_VALIDATION.md).
- One generator and one decoding setup. A generator trained to *use* evidence might behave differently, but Phase 2B's
  D (RA-LoRA) did not.
