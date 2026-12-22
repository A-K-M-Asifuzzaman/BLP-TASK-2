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

## The package to send (owner)

**There is one valid pilot package:** `handoff/phase2d_pilot.zip` on the owner's machine (gitignored: it holds model
weights). It contains the adapter with its licence, the pinned notebook, `START_HERE.md`, `RUN_REPORT.txt` and checksums.

| | Value |
|---|---|
| Bundle SHA-256 | `3f8b51c716e76c0e2a77e820dddaeb775ee93fbfa4d7fec5b763b8c6a158dc83` |
| Notebook's pinned code | `4ec136260945e56e78fbbe837b13287100a26b6a` |
| Adapter SHA-256 (the script refuses any other) | `ddc1b248714c7febbf9c6212b1044611fca5613b0099fd898f354c75e440b3d2` |

**Obsolete, do not use:** every earlier copy, including the bundle with SHA-256 `3cf9a37a...` and any notebook pinned to
`beeb4d6` or `23544cf`. The `beeb4d6` version can stop after the GPU work is done (`PILOT_GO_NO_GO.md`, change log);
`23544cf` is an older draft. The pilot check rejects output from both.

- **Send it privately,** for example through a cloud-drive file shared only with the collaborator's own address (never
  "anyone with the link"), and remove the access after the pilot. In person, AirDrop or a USB stick works too. Do not attach
  it to a GitHub issue, PR or release: this repository is public.
- `scripts/make_handoff.py` built it. It refuses to replace the bundle without `--force`, because a rebuild changes the
  checksum.

## Each run (collaborator)

**For the pilot, follow `START_HERE.md` in the package;** it is the complete version of these steps. This summary also covers
the full run.

1. On kaggle.com: **Create → New Notebook → File → Import Notebook**, and choose `p2d_collaborator.ipynb`.
2. In the right panel, set:
   - **Accelerator:** GPU T4 × 2. Not P100: this torch build does not support it.
   - **Internet:** On. Kaggle requires a phone-verified account for this.
3. Under **Add Input**, add the adapter dataset.
4. **Write down your remaining GPU hours** (shown under Settings or in the editor) before you start.
5. In the first code cell, leave `MODE = "pilot"`, or set `MODE = "full"` once the owner has approved the full run.
   Change nothing else.
6. Click **Save Version → Save & Run All (Commit) → Save**. This runs in the background and stops by itself. Please do
   **not** use an interactive session for the full run: it keeps charging GPU time until you stop it.
7. When the version finishes, open it:
   - **Output** tab: download `p2d_pilot.zip` (or `p2d_full.zip`);
   - **Logs:** download them.
8. **Write down your remaining GPU hours again.**
9. **Send the owner** the zip, the log, and the two quota readings. The output holds no reference answers and no
   credentials.

**If something fails:**
- Send the log. Do not retry with other settings.
- If the run stops at its time limit, the completed settings are kept and the rest are marked *not run*. That is
  expected behaviour, not an error.

## After each run (owner)

```
mkdir -p results/phase2d/kaggle && unzip p2d_full.zip -d results/phase2d/kaggle/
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

## Pilot check (owner)

- When the pilot comes back (do not open the log or the `.json` score files; the check reads them without showing scores):
  ```
  mkdir -p results/phase2d/kaggle && unzip p2d_pilot.zip -d results/phase2d/kaggle/
  python scripts/p2d_pilot_check.py results/phase2d/kaggle/p2d_pilot --log <log> --quota-before <h> --quota-after <h>
  ```
  This applies `PILOT_GO_NO_GO.md`, projects the cost of the full run and shows no scores.
- **After an accepted GO**, the full run uses the same notebook, the same dataset and the same settings, with
  `MODE = "full"` in the first code cell. Nothing else changes. At least 6 GPU-hours must be left.
