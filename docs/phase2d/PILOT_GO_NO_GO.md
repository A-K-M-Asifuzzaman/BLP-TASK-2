# Pilot go/no-go criteria

Written on 2026-12-23, **before any pilot output existed**. They cover feasibility and integrity only.
`scripts/p2d_pilot_check.py` applies them and prints **no score and no score difference**: pilot scores must not
influence conditions or selection. (The Kaggle log does contain them, because the script tests the scoring step.)

| # | Check | GO requires | Why |
|---|---|---|---|
| 1 | Revisions | code commit `4ec1362`, adapter SHA-256, model revision, decoding settings and the 160 question ids all as registered | same experiment as pre-registered |
| 2 | Completeness | all 5 conditions and the E0 control complete on 160 questions, scoring files present, no budget stop | the whole path works on Kaggle |
| 3 | Baseline integrity | at least 90% of C0 answers identical to frozen System C (Mac) | shows the adapter, prompt and evidence are right; an earlier Mac/T4 check gave 97% (233 of 240) |
| 4 | Memory | peak allocated + 1.4 GB is at most 13.5 GB on each T4 (14.6 GB usable) | the full run has a 395-token prompt, the pilot at most 209; at 64 beams that adds about 1.4 GB of cache |
| 5 | Runtime | projected end of generation at most 7,650 s after the script starts (85% of the 9,000 s guard) | leaves a margin, so that no condition is cut |
| 6 | Quota | projected charge at most 6 GPU-h, and at least that much quota left on the account | the approved ceiling |

**Reported, but not a reason to stop:** cut-off, repetition and degenerate answers, and answers that end below the
minimum length after clean-up. They are registered outcomes of the full run (selection criterion 4), so judging them now
would be a selection.

**If only check 5 or 6 fails,** the pre-registration allows dropping a condition *as a whole*, with the drop reported. No
condition or value may be changed. The owner decides.

The full run starts only after the owner accepts the recommendation.

## Change log

- **2026-12-23, before any pilot run:** the pinned code moved from `beeb4d6` to `4ec1362`. CI showed that the two
  parallel scoring processes could both download the METEOR word lists and read a half-written file, which would have
  stopped the run after the GPU work was done. Setup now fetches them once. This is the only change to the script;
  conditions, prompts, decoding, scoring and the six checks are unchanged.
- **2026-12-23, before any pilot run:** the notebook around the pinned script now stops at once if the accelerator is not
  T4 x2 or if too little quota is left, and it records the start time, wall time, GPUs and the quota typed in by the
  collaborator. The pinned code, conditions and six checks are unchanged. **Check 6** uses the collaborator's own reading of
  the quota afterwards if there is one; otherwise it uses a cautious estimate (quota before, minus twice the wall time),
  which is labelled as an estimate in the report.
- **2026-12-23, before any pilot run:** the pilot runs on the authorized Kaggle account (`docs/KAGGLE_ACCOUNTS.md`), started
  by `scripts/p2d_remote.py`, not by a collaborator. For check 6 the script reads the quota itself after the run; the cautious estimate applies only
  if the week has reset in between. The pinned code, conditions and six checks are unchanged.
