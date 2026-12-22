# Training results

All runs, including failed ones, are in `experiments/registry.jsonl`. Raw logs are in `results/kaggle/<run>/`.

## M01: TituLM-3B + LoRA (the Phase 2A model)

| | |
|---|---|
| Base | `hishab/titulm-llama-3.2-3b-v2.0` @ `ce14af76` |
| Data | Bangla train, 13,909 rows; 63 rows (0.45%) truncated at 224 tokens |
| Prompt | `প্রশ্ন: {question}\nউত্তর:`; loss on ` {answer}<eos>` only |
| LoRA | r 16, alpha 32, dropout 0.05, q/k/v/o/gate/up/down; 24.3M trainable parameters |
| Optimisation | AdamW 2e-4, cosine, 3% warm-up, clip 1.0; micro-batch 4 x accumulation 4 x 2 GPUs = 32; **1 epoch**, 434 updates |
| Precision | fp16 base, fp32 LoRA, autocast and GradScaler (scale stayed at 65536: no overflow) |
| Hardware | 2x T4, DDP; peak 12.62 GB allocated per GPU (about 14.0 GB per GPU in nvidia-smi); utilisation 97-100% |
| Time | 743 s training; 225 s greedy decoding of 1,883 dev questions (split over two GPUs) |
| Dev loss | 2.2395 nats per answer token (not comparable to mT5's 2.438: different tokenisers) |
| Weight check | LoRA parameter sums identical on both ranks after training (17.5906) |
| Seed | 42 |

**Training loss** (mean over the 25 updates logged at each step): 2.60 (step 25), 2.27 (75), 2.19 (200), 2.17 (300), 2.25 (425).
After about 100 updates the curve is essentially flat, so one epoch at this learning rate has mostly converged on train
loss. Whether a second epoch helps on dev is untested.

**Why one epoch.** The planned two-epoch run (R01) trained one full epoch and then lost the adapter to our own bug. The
retry had to fit the remaining budget, and one DDP epoch was what fitted.

**Final Phase 2A system** = this M01 adapter + answer-only 4-gram ban at decoding (no retraining). See
ERROR_ANALYSIS.md section 4 and EVALUATION.md.

## Sanity checks done before and during training

- `tests/test_pipeline.py`: the prompt is identical with or without the answer field; masked labels cover exactly
  ` answer<eos>`; the decoded label equals the reference.
- Found and fixed before any GPU run: the tokenizer's default clean-up silently removed real spaces before punctuation when
  decoding generated text (103 of 1,883 dev references would not have round-tripped).
- DDP logic tested on CPU with two `gloo` processes and a tiny random Llama: shard merge, adapter save, identical weights.
- Zero-shot generations of the base model (probe log) never stop, so the eos token in training is essential. After
  fine-tuning, no answer starts a new "প্রশ্ন:" block, but 9.2% fall into repetition loops (see ERROR_ANALYSIS.md).

## Failed or partial attempts (kept as evidence)

| Run | What went wrong | Fixed by |
|---|---|---|
| P01 | `torchao` 0.10 in the Kaggle image breaks `peft`; comparison models OOM because the previous one was not freed | uninstall torchao; one process per model |
| P02 | LoRA OOM at micro-batch 16, length 384 | micro-batch 4 to 8, length 224 to 256 |
| R01 | micro-batch 8 OOM on the longest batch (caught in the first second by putting it first); micro-batch 4 trained one epoch, then the dev-loss pass at batch 32 OOM'd and our retry wrapper **deleted the saved adapter** | dev loss at batch 8 and wrapped; no deleting fallback |
| M01 | dev-test decoding cut at 26 minutes by our own budget cap | dev-test answers generated locally on the Mac GPU (inference only) |
