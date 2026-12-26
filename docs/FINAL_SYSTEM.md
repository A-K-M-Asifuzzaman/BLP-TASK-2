# Final system and submission pipeline

## Selection

**Final system as of 2026-12-22: System C with greedy decoding.** Phase 2D can only change the *decoding* of C, and only
if a condition passes every criterion in `docs/phase2d/PREREGISTRATION.md`. If the Phase 2D run never happens, or nothing
passes, C stays final.

| Part | Value |
|---|---|
| Generator | `hishab/titulm-llama-3.2-3b-v2.0` @ `ce14af760eff9f6eeed2c44d35266e2e038b688a`, fp16 |
| Adapter | LoRA r16, one epoch on Bangla train; `adapter_model.safetensors` SHA-256 `ddc1b248714c7febbf9c6212b1044611fca5613b0099fd898f354c75e440b3d2` |
| Evidence | the 2 most similar train questions with their answers: char 3-5-gram TF-IDF, question text only, answers cut to 40 words, most similar last |
| Decoding | greedy, up to 160 new tokens, 4-gram ban inside the answer only |
| Scores (our local run of the official scorer) | dev 0.5441; dev-test 0.5271 |
| Official leaderboard result | **none: nothing has been submitted** |
| Human check of factual correctness | **not performed** |

**Why not the higher-scoring dense retriever (dev 0.5538)?** It failed the pre-registered length-matched control, and its
gain sits on questions whose answer has a near-equivalent in train (`docs/phase2c/RETRIEVAL_RESULTS.md`).

## Pipeline

```
questions (.jsonl: id, lang, question)
  -> TF-IDF top-2 over the 13,909 train questions          p2d.py: predict_rows()   (no reference is ever read)
  -> TituLM-3B + LoRA, greedy, answer-only 4-gram ban      p2d.py: worker()
  -> task.jsonl + task.zip + official format check         scripts/make_submission.py
  -> independent check before any upload                   scripts/validate_submission.py
```

What has been checked:

| Check | Result |
|---|---|
| The pipeline's contexts equal System C's on dev questions | identical (`tests/test_phase2d.py`) |
| End-to-end run on a blind question file, with a tiny random model | passes the official format checker, on the Mac and in CI with the Kaggle image's library versions |
| Frozen dev contexts rebuild byte-identically on Linux | yes (CI) |
| Existing dev-test file for C (`submissions/devtest_p2b_C`, not uploaded) | valid: 3,667 rows, none missing or empty |
| Full pipeline with the real 3B model on a Kaggle T4 | **not yet run** (waits for the blind test) |

## Blind-test submission: steps and dates

1. **By 24 January 2027 (owner):** register the team. Registration closes that day, and one account per team is allowed.
2. **From 15 January 2027:** the organisers release the blind test (500 Bangla questions, according to their website).
3. **Authorized Kaggle account:** run `notebooks/kaggle/final_test_collaborator.ipynb` after the owner's go-ahead. Estimate: 10-20
   minutes wall time on T4 x2, 0.4-0.7 GPU-h; the script stops generating 45 minutes after it starts.
4. **Owner:** check the downloaded file, then upload `task.zip` before **31 January 2027** to
   https://eval.qcri.org/web/challenges/challenge-page/6/overview (the README's submission site; its one mention of Codabench
   and the task website's `eval.ai` link differ, see `docs/phase2a/OFFICIAL_RULES.md`):
   ```
   python scripts/validate_submission.py <downloaded>/submission/task.zip --questions <official test file>
   ```
   Uploading needs the owner's separate decision; no script here uploads anything.
5. **By 15 February 2027:** submit the paper. Only teams on the evaluation leaderboard can.

## Text for the submission form

The organisers ask for the team name and a short description of the method with each upload, and whether data beyond the
MultiNativQA train and dev splits was used. Draft for the current final system, to be checked against the live form:

- **Team name:** EDU-NLP (proposed, waiting for the owner's final confirmation; must match the registration)
- **Track:** 2A, Bangla (`bn`) only
- **Model name in the file:** the value the pipeline writes to `task.jsonl` (one name for all rows)
- **Method:** "TituLM-Llama-3.2-3B v2.0 fine-tuned with LoRA (r=16, one epoch) on the Bangla training split. For each
  question, the two most similar training question-answer pairs (character TF-IDF on the question text) are placed in the
  prompt. Greedy decoding with a ban on repeated 4-grams inside the answer."
- **Additional data:** "None. Only the Bangla MultiNativQA training split was used for fine-tuning and retrieval; the dev
  split was used for model selection only. The base model's own pre-training data is described by its authors."

If Phase 2D selects another decoding, only the last sentence of the method changes.

**Rules that are easy to miss** (official README, read again 2026-12-23: unchanged since the pinned commit `de491fe`): the most recent upload counts as the final submission;
one account per team; the zip must hold exactly one file, named `task.jsonl`.
