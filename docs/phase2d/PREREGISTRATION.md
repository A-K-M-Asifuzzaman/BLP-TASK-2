# Phase 2D pre-registration: answer-length and recall calibration of frozen System C

Written and committed **before any Phase 2D generation**. The only data facts used to set the conditions come from the
**train** split, not from dev. The C answer-length figure below was measured in Phase 2B and is quoted only as
motivation. Nothing in this file will be edited after results exist; deviations go into RESULTS.md.

## Question

C's answers are short: a median of 16 generator tokens (13 words) on dev, against a median of 46 tokens (27 words) for
train references. BERTScore recall trails precision (0.51 vs 0.61). **Does forcing or favouring longer decoding raise
official BERTScore F1 on questions without train twins, without degrading Bangla quality?**

## Fixed system

**Unchanged across conditions:**
- **Generator:** I1b. TituLM-3B `hishab/titulm-llama-3.2-3b-v2.0` @ `ce14af760eff9f6eeed2c44d35266e2e038b688a`, with
  the LoRA adapter whose `adapter_model.safetensors` has SHA-256
  `ddc1b248714c7febbf9c6212b1044611fca5613b0099fd898f354c75e440b3d2`, merged in fp16.
- **Evidence:** C's 2 TF-IDF train QA pairs (`data/rag/dev.jsonl`, SHA-256 `821d1a0f…7c9a`, rebuilt and checked in
  the notebook).
- **Prompt:** `rag2`.
- **Decoding:** `max_new_tokens` 160, answer-only 4-gram ban, `clean()` post-processing, batch 16.
- **Scorer:** the official one (banglabert layer 9 @ `9ce791f`, bert-score 0.3.13).

There are no weight changes and no training.

## Conditions (dev, 1,883 questions)

All conditions run in the same Kaggle session on the same hardware.

| Label | Decoding | Why this value (fixed in advance) |
|---|---|---|
| **C0** | greedy (= frozen C) | baseline, regenerated on the same hardware |
| **M24** | greedy, `min_new_tokens=24` | 25th percentile of train answer length in generator tokens |
| **M46** | greedy, `min_new_tokens=46` | median train answer length (46 tokens) |
| **B4** | beam 4, `length_penalty=1.0` | beam search alone (HF default length normalisation) |
| **B4L2** | beam 4, `length_penalty=2.0` | beam search favouring longer hypotheses |
| **E0** | C0's answer + " " + the question | **no-information length control.** No generation; it tests whether simply adding on-topic tokens raises F1. |

Train answer lengths (TituLM tokenizer, 13,909 answers):
- percentiles p10 / p25 / p50 / p75 / p90 = 10 / 24 / 46 / 64 / 77 tokens;
- 1.73 tokens per word.

## Primary analysis

- **Metric:** official BERTScore F1.
- **Primary slice:** `overlap=none & semantic=clean`. That is 974 dev questions with no lexical overlap and no
  semantic answer twin in train (e5 cosine < 0.95); the flags are pinned in `configs/flags_semtwin_dev.json`, from
  Phase 2C. This is the clean generalisation slice.
- **Family:** {M24, M46, B4, B4L2} − C0.
- **Test:** paired bootstrap, unit = dev question, 10,000 resamples, seed 0; two-sided p; **Holm** over the 4
  comparisons at α = 0.05.

## Secondary (descriptive)

- **Slices:** overall; overlap none / near / exact; `none&semantic=twin`; region; category.
- **Recall and precision:** BERTScore recall and precision separately.
- **Answer quality:** answer length (words; `answer_tokens` = the final answer re-tokenized with the generator
  tokenizer); truncated share (`answer_tokens` ≥ 155, an approximation of hitting the 160-new-token cap); repetition share (one word ≥ 30% of an answer of ≥ 8 words); degenerate share; script fidelity.
- **Hardware parity:** C0 (T4) vs Phase 2B C (Mac MPS): F1 difference with CI, and the identical-answer rate.
- **Cost:** generation seconds per condition, per GPU.

## Decision rule (frozen)

A condition X is **preferred over C0** only if **all** of the following hold.

1. **Clean generalisation gain.** X − C0 on `none&semantic=clean` has diff > 0 and Holm-adjusted p < 0.05.
2. **No degradation.** The lower 95% bound of X − C0 is above −0.005 both overall and on `overlap=none`.
3. **Not a free-length artefact.** X − E0 on `none&semantic=clean` has a 95% CI lower bound above 0.
4. **Bangla quality.**
   - Script fidelity is at least C0 − 0.005.
   - Degenerate share is at most C0 + 0.01.
   - Repetition share is at most C0 + 0.02.
   - Truncated share is at most C0 + 0.02.
5. **Cost.** Generation seconds are at most 4 × C0's in the same run.

**Selection.**
- If several conditions pass, the one with the largest clean-slice gain is preferred; within 0.001, the cheaper one.
- **If none pass, C (greedy) stays the final system.**
- The preferred condition changes decoding only. The weights and evidence are those of C.

**Human factuality.** Not performed in this phase; the owner made it optional. Any selected condition is reported as
**metric-selected, factuality unverified**. Longer answers can add unsupported claims, and BERTScore does not detect
that.

## Pilot

- **What:** MODE=pilot runs every condition on 160 dev questions (random seed 0) to measure speed, memory and
  truncation.
- **What it is not used for:** pilot scores are not used for any decision, and no condition or value may change after
  the pilot. If the pilot shows a condition cannot fit the runtime cap, that condition is dropped *as a whole* and the
  drop is reported.

## Compute (Kaggle 2×T4; collaborator account, alias `secondary`; launched by the collaborator)

The estimates come from Phase 2A M01: plain-prompt dev generation took about 220 s per T4 for 942 questions. The rest
was extrapolated conservatively: rag2 prompts, batch 16, and beam 4 at about 3× greedy.

| Run | Work | Estimated wall time | Estimated GPU-h charged (about 2× wall on 2×T4) | Hard cap (in-script guard) |
|---|---|---|---|---|
| Pilot | 160 questions × 5 generated conditions + scoring | 20-30 min | 0.7-1.0 h | generation 30 min (BUDGET_S=1800); about 50 min session |
| Full | 1,883 × 5 + scoring 6 files | 1.5-2.0 h | 3.0-4.0 h | generation 150 min (BUDGET_S=9000); about 3 h session, at most about 6 GPU-h |

The guard stops generation at the cap, saves complete conditions and marks incomplete ones as *not run*. Incomplete
conditions are excluded from the analysis, not extrapolated.

- **The primary account is not used.**
  *Changed 2026-12-23, before any GPU run of this phase:* the runs use the authorized Kaggle account
  (`docs/KAGGLE_ACCOUNTS.md`), which this section called `secondary` and described as a collaborator's. Conditions, code,
  caps and criteria are unchanged.
- **Dev-test is not used** in Phase 2D. Hidden-test predictions are produced only after the organisers release the test
  set (15 January 2027), with the selected decoding.
