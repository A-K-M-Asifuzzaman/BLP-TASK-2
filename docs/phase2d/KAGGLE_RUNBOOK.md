# Running the Phase 2D notebook on Kaggle

The runs use the authorized Kaggle account (`docs/KAGGLE_ACCOUNTS.md`). Scripts do everything after the sign-in.

## What the run does

The notebook generates Bangla answers for the 1,883 dev questions with a frozen model (no training) under 5 decoding
settings, and scores them with the official metric. Details are in `docs/phase2d/PREREGISTRATION.md`.

| Run | When | GPU | Estimated wall time | Estimated GPU-h charged | Built-in stop |
|---|---|---|---|---|---|
| **Pilot** | first | T4 × 2 | 20-30 min | 0.7-1.0 h | generation stops 30 min after the script starts |
| **Full** | only after the owner approves it, using the pilot's timing | T4 × 2 | 1.5-2.0 h | 3.0-4.0 h | generation stops 150 min after the script starts; at most about 6 GPU-h |

The estimates assume that Kaggle charges a T4 × 2 session at twice its wall time. One measured session was charged at about
its wall time; the higher figure is kept as the cautious bound.

## Steps

| Step | Command | What it does |
|---|---|---|
| 1 | `kaggle auth login` | the owner signs in to the authorized account, once |
| 2 | `python scripts/p2d_remote.py publish` | private model dataset and private notebook; Kaggle runs the notebook once **on CPU** as a set-up test (no GPU quota) |
| 3 | `python scripts/p2d_remote.py launch --go "<approval>"` | checks the launch conditions, quota, set-up test and that the pilot has not run before; then starts it once on GPU T4 x2. Without `--go` it only checks |
| 4 | `python scripts/p2d_remote.py watch` | waits for the end, downloads output and log, runs the six pilot checks without showing scores |

The notebook stops within seconds, before using noticeable quota, if the GPU type is wrong or too little quota is left. A
failed run is not repeated without a new approval.

- **The pilot** is only checked for speed, memory and truncation. Its scores are not used for any decision.
- **The full run** (`MODE = "full"`, at least 6 GPU-hours) has no launch command yet: it needs an accepted GO and a separate
  approval. Its report: `python scripts/p2d_report.py results/phase2d/kaggle/p2d_full`.
- **After each run**, fill in `gpu_h_charged` in `experiments/gpu_ledger.jsonl` from the quota readings.

## Later: blind-test predictions

Use `notebooks/kaggle/final_test_collaborator.ipynb` after the organisers release the test set (15 January 2027) and the
owner has given the go-ahead. It needs one extra input: a private dataset holding the official
Bangla test file. Set `INPUT` to its path. Estimate: 10-20 minutes wall time, 0.4-0.7 GPU-h. See `docs/FINAL_SYSTEM.md`.
