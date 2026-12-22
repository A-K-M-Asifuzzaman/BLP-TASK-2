# Phase 2B compute

The approval was for up to 2.0 additional Kaggle GPU-hours. All training ran on Kaggle (2x T4, DDP). All inference and
scoring ran on the Mac (M3 Pro, MPS, fp16) and cost no GPU quota.

| Run | What | Kernel wall time | Charged (quota before -> after) | Runtime estimate (2 GPUs x script time) |
|---|---|---|---|---|
| P2B-pilot | 25 steps at K=3: memory and speed; micro-batch 4 OOM, then micro-batch 2 | about 7 min | **0.34 h** (13.64 -> 13.98) | 2 x 393 s = 0.22 h |
| D-train | 1 epoch of retrieval-augmented LoRA at K=2, 435 steps | 2,120 s script | **1.20 h** (13.98 -> 15.18) | 2 x 2,120 s = 1.18 h |
| **Total** | | | **1.54 h of 2.0** | 1.40 h |

**Notes**
- **Shared account.** The Kaggle account also runs another project's kernels. One of them started in the same minute as
  D-train, so the quota change is an upper bound for our usage. The charged figure above is the one counted against the
  approval.
- **Overhead.** The quota is charged at about 2x wall time plus a fixed start-up cost. That cost is why the short pilot
  was charged 0.34 h for 7 minutes.
- **Guards.** D-train had a training stop at 40 minutes, with a resumable checkpoint, and a hard kernel timeout at 45
  minutes. It finished in 35 minutes, so neither guard fired.
- **Remaining.** About 0.46 GPU-h of the approval is unused. None was needed for inference.

| Local inference (Mac MPS) | Items | Time |
|---|---|---|
| C: I1b + 2 retrieved pairs, batch 16 | 1,883 dev | about 25 min (a first attempt at batch 48 stalled in GPU memory and was stopped) |
| D, E, F, C-shuf | 1,883 dev each | see `results/phase2b/dev/*.meta.json` |

The checkpoint is `checkpoints/p2b_rag2_epoch1/` (gitignored). Its `adapter_model.safetensors` has SHA-256
`84a8ea08cbc9b4e8c87878745a64e7fb48e966233331cb990f918809e8b20c6b`. The Phase 2A adapter
`checkpoints/m01_epoch1/adapter_model.safetensors` has SHA-256
`ddc1b248714c7febbf9c6212b1044611fca5613b0099fd898f354c75e440b3d2`.
