# Running the Phase 2D notebook on Kaggle

These instructions are for the collaborator, who runs the notebook from their own Kaggle account, and for the study
owner, who prepares and approves each run.

Nobody shares a Kaggle login or API key. The collaborator signs in to Kaggle in the browser as usual and runs a public
notebook file. Nothing in it reads or needs credentials.

## What the run does

The notebook generates Bangla answers for the 1,883 dev questions with a frozen model (no training) under 5 decoding
settings, and scores them with the official metric. Details are in `docs/phase2d/PREREGISTRATION.md`.

| Run | When | GPU | Estimated wall time | Estimated GPU-h charged | Built-in stop |
|---|---|---|---|---|---|
| **Pilot** | first | T4 × 2 | 20-30 min | 0.7-1.0 h | generation stops 30 min after the script starts |
| **Full** | only after the owner approves it, using the pilot's timing | T4 × 2 | 1.5-2.0 h | 3.0-4.0 h | generation stops 150 min after the script starts; at most about 6 GPU-h |

Kaggle charges a T4 × 2 session at about twice its wall time.

## How a run works (no file transfers)

| Step | Who | What |
|---|---|---|
| 1 | script, owner's login | `python scripts/p2d_remote.py publish`: private model dataset, shared read-only with the collaborator; private notebook with the dataset attached. Kaggle runs it once **on CPU** as a set-up test (no GPU quota) |
| 2 | owner, once | On the notebook's page: **Share** -> add the collaborator's username -> *can view*. Kaggle's command-line tool cannot do this |
| 3 | **collaborator** | The five steps below |
| 4 | script, owner's login | `python scripts/p2d_remote.py watch`: waits for the shared copy to finish, downloads output and log, runs the six pilot checks without showing scores |

**Why step 3 cannot be automated.** Kaggle's terms do not allow sharing an account or password, so nobody and nothing else
may start a run on the collaborator's account. Reading a notebook that its author has shared with you is a normal Kaggle
feature.

## Each run (collaborator, about 3 minutes)

In your own browser, signed in as yourself. Never send anyone a password or an API key.

1. Open the notebook link you received and choose **Copy & Edit**.
2. In the right-hand panel: Accelerator **GPU T4 x2**, Internet **On** (needs a phone-verified account). The model file must be
   listed under *Input*.
3. In the first code cell, replace `None` in `QUOTA_BEFORE = None` with your remaining GPU hours, shown in the same panel.
   Change nothing else.
4. **Save Version -> Save & Run All (Commit) -> Save.** You can close the browser.
5. **Share** your copy: add the study owner's username, *can view*. Keep it private otherwise.

The notebook stops within seconds, before using noticeable quota, if the GPU type is wrong or too little quota is left. If it
fails later, please do not run it again: the owner can see the log.

**Fallback without sharing:** `handoff/phase2d_pilot.zip` (owner's machine, SHA-256
`3f8b51c716e76c0e2a77e820dddaeb775ee93fbfa4d7fec5b763b8c6a158dc83`) holds the same model and pinned code
(`4ec136260945e56e78fbbe837b13287100a26b6a`) with its own `START_HERE.md`. Every bundle or notebook pinned to `beeb4d6` or
`23544cf` is obsolete; the pilot check rejects their output.

## After each run (owner)

`p2d_remote.py watch` has already unpacked the output. For the full run, then:

```
python scripts/p2d_report.py results/phase2d/kaggle/p2d_full
```

- **Record the run** in `experiments/gpu_ledger.jsonl`:
  - project `BLP`, account `secondary`, launched by the collaborator;
  - quota before and after;
  - the approval it was charged to.
- **The pilot** is only checked for speed, memory and truncation. Its scores are not used for any decision.

## Later: blind-test predictions

Use `notebooks/kaggle/final_test_collaborator.ipynb` after the organisers release the test set (15 January 2027) and the
owner has given the go-ahead. The preparation and steps are the same, plus one extra input: a dataset holding the official
Bangla test file. Set `INPUT` to its path. Estimate: 10-20 minutes wall time, 0.4-0.7 GPU-h. See `docs/FINAL_SYSTEM.md`.

## Pilot check by hand (only for the fallback bundle)

- When the pilot comes back (do not open the log or the `.json` score files; the check reads them without showing scores):
  ```
  mkdir -p results/phase2d/kaggle && unzip p2d_pilot.zip -d results/phase2d/kaggle/
  python scripts/p2d_pilot_check.py results/phase2d/kaggle/p2d_pilot --log <log> --quota-before <h> --quota-after <h>
  ```
  This applies `PILOT_GO_NO_GO.md`, projects the cost of the full run and shows no scores.
- **After an accepted GO**, the owner publishes the same notebook with `MODE = "full"` and the collaborator repeats the five
  steps. Nothing else changes. The notebook requires at least 6 GPU-hours.
