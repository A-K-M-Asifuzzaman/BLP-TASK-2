# Kaggle execution and GPU budget

Account: the one the Kaggle CLI is logged in to (`scripts/kaggle_user.py`). This machine's `kaggle.json` names a second account,
which was **not** used. All kernels are private script kernels built by `scripts/push_kernel.py`. Each one bundles `src/`, clones
the official repo at the pinned commit, verifies data hashes, then runs one script from `notebooks/kaggle/`.

## Environment (from `pip_freeze.txt` and the logs)

2x Tesla T4 (15 GB each, no native bf16), driver 580, CUDA 13.0, Python 3.13, torch 2.11.0+cu130, transformers 5.17.0,
peft 0.21.2. The image ships torchao 0.10, which this peft refuses to load beside, so it is uninstalled during setup.
P100 is the only other GPU type the CLI offers. We did not use it: this torch build targets CUDA 13, which drops Pascal GPUs
such as the P100.

## Quota

Brief: at most **3.0 GPU-hours** for Phase 2A. Quota at start: 5.48 h used of 30 h (weekly reset 26 Dec 2026).

| Run | What | Wall time | Charged (from `kaggle quota`) | Cumulative |
|---|---|---|---|---|
| P01 probe v1 | hardware, scorer parity, failed comparisons | about 6 min | 0.15 h | 0.15 h |
| P02 probe v2 | candidate NLL, mT5 memory and speed | about 8 min | 0.34 h | 0.49 h |
| R01 main v1 | LoRA lost (bug), mT5 1 epoch done | 47 min | 1.46 h | 1.95 h |
| M01 | TituLM LoRA, DDP, 1 epoch, plus dev generation (dev-test cut by the cap) | about 27 min | 1.04 h | **2.99 h** |

**Total: 2.99 of 3.0 approved GPU-hours.** The account read 8.47 h used of 30 h after M01. No GPU budget remains for Phase 2A.
Everything after M01 (dev-test decoding, improvement attempts, all scoring) ran on the Mac GPU as inference only.

**Finding:** a 2xT4 session is charged at about twice its wall time: R01 ran 47 minutes and was charged 1.46 h. After R01 we
used both GPUs for one job (DDP training, then split generation) instead of leaving one idle, and capped M01 at a 30-minute
kernel timeout so that it could not exceed the remaining 1.05 h.

## Resumability and checkpoints

`src/lm.py` saves the adapter and optimizer, scaler and scheduler state at every epoch boundary and resumes from the newest
`epoch*/state.pt`. A `--stop-at` time guard saves a `_partial` checkpoint before the budget runs out. The per-epoch dev-loss
pass is wrapped so that it cannot destroy a saved adapter (the R01 failure).
