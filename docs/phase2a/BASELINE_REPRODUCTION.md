# Baseline reproduction (mT5-base)

## Status: **incomplete.** One of the five official epochs was run, and 0.5081 has **not** been reproduced.

| System | Split | BERTScore F1 | P | R | ROUGE-L | METEOR | BLEU | Script | Answer words (ref) |
|---|---|---|---|---|---|---|---|---|---|
| Organisers' mT5-base, 5 epochs (reported, not run by us) | dev-test | **0.5081** | 0.5833 | 0.4585 | 0.1738 | 0.1046 | 0.0097 | n/a | n/a |
| Organisers' mT5 entry on the public leaderboard | dev-test | 0.508067 | 0.583287 | 0.458532 | 0.173784 | 0.104588 | 0.009665 | n/a | n/a |
| **Ours: official script, 1 of 5 epochs (B01)** | dev | 0.5027 | 0.5830 | 0.4510 | 0.1735 | 0.1004 | 0.0038 | 0.9995 | 7.8 (26.4) |
| **Ours: official script, 1 of 5 epochs (B01)** | dev-test | 0.4903 | 0.5931 | 0.4254 | 0.1642 | 0.0884 | 0.0029 | 0.9997 | 7.6 (29.2) |

B01 is 0.018 below the reported figure on dev-test. It has the same high precision and low recall pattern, with even shorter answers.
We cannot say how much of the gap the four missing epochs would close. Dev loss after one epoch was 2.438.

## Why the full recipe was not run

Measured on a Kaggle T4 (probe P02; T4 has no native bf16, and the script falls back to fp32):

| Configuration | Fits 15 GB? | Projected time for 5 epochs |
|---|---|---|
| Official: micro-batch 8, accumulation 4, target 512 | **No**: OOM (logits of 8 x 512 x 250k vocabulary) | n/a |
| Micro-batch 2 x 16, target 512 (same effective batch, same targets) | yes, 13.1 GB peak | **4.0 GPU-h** |
| Micro-batch 4 x 8, target cap 256 (affects 87 of 13,909 train answers) | yes, 13.0 GB peak | **2.3 GPU-h** |
| As above with emulated bf16 | yes | 2.7 GPU-h |

The Phase 2A budget was 3 GPU-hours for everything. A 2xT4 session turned out to be charged at about twice its wall time.
The full baseline would have used the whole budget or more, so we followed the brief: the organisers' number stays an
external reference, and the local run is labelled partial.

## What B01 changed, and nothing else

Run R01, GPU 1, through `runpy` on the unmodified `baselines/mt5_baseline.py` at commit `de491fe8`:

- `--epochs 1`: budget (the schedule length shrinks accordingly);
- `--batch-size 4 --grad-accum 8`: same effective batch of 32; memory;
- `--max-target-length 256`: memory, see table;
- `torch.cuda.is_bf16_supported` patched to return False: T4 reports emulated bf16 as "supported", and the recipe is meant to
  run in bf16 or fp32, never fp16;
- one GPU visible: with two, the HF Trainer would silently use DataParallel and double the batch;
- generation: the script's own decoding settings (`Answer in Bangla: {q}`, source 256, beam 4, `no_repeat_ngram_size=3`,
  at most 512 new tokens), run by our code at batch 32 so we could produce dev and dev-test answers in one pass. The script
  was pointed at an 8-row dummy test file.

Library versions are those of the Kaggle image: transformers 5.17.0 and torch 2.11.0+cu130 (`results/kaggle/R01/pip_freeze.txt`).
The organisers' versions are unknown. Under transformers 5.17 the Trainer logs training loss multiplied by the accumulation
steps (46.9 at the first log). Evaluation loss is unaffected.

## Behaviour of B01 (diagnostics from `src/analyze.py`)

| | Dev | Dev-test |
|---|---|---|
| Answer under 30% of the reference length (reference at least 10 words) | 43.0% | 60.3% |
| Answer mostly restates the question | 28.6% | 28.2% |
| Reference has a number, and the answer contains one of the reference's numbers | 7.1% | 6.5% |
| F1 on exact / near / no train overlap | 0.499 / 0.508 / 0.501 | 0.511 / 0.501 / 0.484 |

A typical answer rephrases the question as a definition ("ভিসা পাসপোর্ট হল একটি ব্যক্তিগত ভিসা যা ..."). The overlap breakdown shows
the one-epoch model is not reproducing train answers.

## Artefacts

- Predictions: `results/dev/mt5_1ep.jsonl`, `results/dev_test/mt5_1ep.jsonl` (generated answers only, no references).
- Metrics: `results/{dev,dev_test}/mt5_1ep.json` (with slices), `.items.jsonl` (per item), `.diag.json`.
- Trainer state and log: `results/kaggle/R01/`.
- Checkpoint: not kept. 2.3 GB, deleted with the session, and cheap to rebuild with the command above.
