# Research execution status: BLP-2027 Task 2 (2A-bn)

Updated 2026-12-26.

| Phase | State | Outcome |
|---|---|---|
| 2A baseline, fine-tuning | complete (in `main`) | I1b: dev 0.5126, dev-test 0.4948 |
| 2B retrieval | complete (in `main` via PR #4; PR #2 still open) | **System C**: dev 0.5441, dev-test 0.5271 |
| 2C stronger retrieval | complete, accepted by the owner (in `main` via PR #4; PR #3 still open) | no candidate passes the frozen rule; C retained |
| 2D answer length | **pilot approved, not run**: runs on the authorized Kaggle account; go/no-go criteria fixed beforehand (`docs/phase2d/PILOT_GO_NO_GO.md`) | model file and notebook are private on that account, and the CPU set-up test passed there on 2026-12-23 (32 s, no GPU quota); the start date has passed, but Kaggle allows only one active account and the earlier one is not closed yet (`docs/KAGGLE_ACCOUNTS.md`), so nothing was launched; the full run needs a separate approval |
| Human factuality review | **not performed** (optional by owner decision); packages ready | no factuality claim is made |
| Blind-test submission | **not possible before 15 January 2027** | pipeline ready, tested with a tiny model only |
| Paper | draft complete except pending results: content ends on page 3 of 4, an anonymous review version builds, `aclpubcheck` passes, numbers checked against result files | Phase 2D and blind-test results; final confirmation of team name (EDU-NLP), author order and contact address |

**Compute so far:** 4.53 Kaggle GPU-hours (Phase 2A 2.99, Phase 2B 1.54), all on the earlier account (`docs/KAGGLE_ACCOUNTS.md`); Phase 2C and 2D: 0.
From Phase 2D on, no model inference runs on the Mac.

---

# Phase 2B record

## Phase 2B (branch `research/blp-task2-phase2b`): complete, stopped at the gate

**Best system: C.** The Phase 2A model (I1b) with the 2 most similar train QA pairs in its prompt. No new training.
- dev 0.5441; dev-test 0.5271.
- dev-test vs I1b: +0.0323 [0.0280, 0.0365]; on no-overlap items +0.0207.
- Ties the copy-nearest control overall on dev-test (+0.0039, not significant).

**Retrieval-augmented LoRA (D)** trained leakage-safe: dev 0.5398. It gave no gain over prompting (pre-registered P3
failed).

**Factuality review (provisional, Claude labels; needs a human check):** retrieval raises the score from 0.42 to 0.67.
The copy baseline is as factual as C, despite its low BERTScore on no-overlap items.

**Compute:** 1.54 of the 2.0 approved Kaggle GPU-hours. **No EvalAI upload.**

Details: `docs/phase2b/RESULTS.md`, `OVERLAP_AND_LEAKAGE.md`, `PAPER_AND_NEXT.md`, `COMPUTE.md`, `PREREGISTRATION.md`.

---

# Phase 2A record (historical)

Updated 2026-12-22. Branch `research/blp-task2-phase2a`. **Phase 2A is at its decision gate. Phase 2B has not started.**

## Final Phase 2A system

TituLM-Llama-3.2-3B v2.0 + LoRA (r16, 1 epoch, 2x T4), with greedy decoding and an n-gram ban applied only to the answer
tokens (I1b).

| Split | BERTScore F1 | ROUGE-L | Script fidelity |
|---|---|---|---|
| dev | 0.5126 | 0.1701 | 0.9910 |
| dev-test | 0.4948 | 0.1565 | 0.9918 |

Against our 1-epoch run of the official mT5 recipe on dev-test (0.4903): +0.0044, 95% CI [0.0008, 0.0085]. Against
copying the nearest train answer on dev-test (0.5232): -0.0284. Organisers' reported mT5 on dev-test: 0.5081 (official README). Public leaderboard top: 0.5837. **No
submission has been made.**

## Task checklist

| # | Task | State | Where |
|---|---|---|---|
| 1 | Repository | done; branch pushed, PR open, not merged | this file |
| 2 | Official rules | done | docs/phase2a/OFFICIAL_RULES.md |
| 3 | Data audit | done | docs/phase2a/DATA_AUDIT.md |
| 4 | Scorer validation | done; regression test | tests/, configs/scorer_regression.json |
| 5 | mT5 baseline | **partial**: 1 of 5 epochs (budget) | docs/phase2a/BASELINE_REPRODUCTION.md |
| 6 | Candidate choice | done (TituLM-3B, by measured NLL and tokenisation) | docs/phase2a/MODEL_SELECTION.md |
| 7 | Training | done, 1 epoch (planned 2; R01 adapter lost to a bug) | docs/phase2a/TRAINING_RESULTS.md |
| 8 | Evaluation and error analysis | done; factuality labels by Claude, **need a human check** | docs/phase2a/EVALUATION.md, ERROR_ANALYSIS.md |
| 9 | One improvement | done: attempt 1 rejected, attempt 2 adopted | docs/phase2a/ERROR_ANALYSIS.md section 4 |
| 10 | Kaggle budget | 2.99 of 3.0 GPU-h used | docs/phase2a/KAGGLE_EXECUTION.md |
| 11 | Submission pipeline | done; dev-test file built and checked, **not uploaded** | scripts/make_submission.py |
| 12 | Paper outline | done | paper/OUTLINE.md, docs/phase2a/SCIENTIFIC_FINDINGS.md |

## Blockers and open decisions for you

1. **No GPU budget is left.** Phase 2B's recommended experiment needs about 1.5-2 Kaggle GPU-h, which needs your approval.
2. **Human check of factuality labels.** The 60-item sample in `results/dev/m01.review_claude_labels.csv` was labelled by
   Claude.
3. **EvalAI upload.** The dev-test file is ready. Uploading is your decision (100 submissions a day are allowed; the
   development phase ends 2027-01-15).
4. **Baseline.** The full 5-epoch mT5 reproduction (about 2.3-4 GPU-h) was not run.

## Recommended next step (not started)

Retrieval-augmented LoRA over train QA pairs, retrieved leave-one-out and evaluated per overlap slice. See
docs/phase2a/PHASE2B_RECOMMENDATION.md.

## Reproduce

`README.md` covers setup. Every run, including the failed ones, is listed in `experiments/registry.jsonl`. The exact
Kaggle scripts are in `notebooks/kaggle/`. Raw logs and `pip_freeze` files are in `results/kaggle/`.
