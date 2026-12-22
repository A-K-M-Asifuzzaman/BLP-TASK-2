# Model selection

**Choice for Phase 2A: `hishab/titulm-llama-3.2-3b-v2.0` (revision `ce14af760eff9f6eeed2c44d35266e2e038b688a`).**
It is Llama-3.2-3B continually pre-trained on about 37B Bangla tokens with an extended Bangla tokenizer
(Nahin et al., 2025, Findings of ACL). We fine-tune it with LoRA in fp16 on one T4. Licence: Llama 3.2 community licence.

## Candidates considered

All public, ungated, and loadable with the Kaggle image (transformers 5.17).

| Model | Params | Bangla tokens/word | Zero-shot NLL (nats/word, 300 dev answers) | Notes |
|---|---|---|---|---|
| **TituLM-Llama-3.2-3B v2.0** | 3.3B | **1.72** | **4.14** | base LM, Bangla pre-training; fp16-safe Llama architecture |
| Qwen2.5-1.5B-Instruct (starter default) | 1.5B | 7.12 | 8.02 | 30% of reference answers exceed the starter's 256-token output limit |
| Gemma-4-E2B-it | 5.1B total | 1.75 | 9.89 | strong instruction following; bf16-only on a T4 that emulates bf16 |
| Gemma-3-4B-it | 4.3B | 1.75 | 10.15 | same bf16 issue; a known fp16 overflow risk |
| Qwen3.5-2B | 2.3B | 4.50 | not measured | tokenizer 2.6x less efficient than TituLM |
| Sarvam-1 | 2.5B | 2.05 | not measured | Indic base LM, Bangla included |
| TigerLLM-9B-it / Aya-family | 9B+ | n/a | not measured | too large for a 3 h T4 budget with LoRA in fp16 |

**What the NLL comparison shows.** Each model saw the same 300 dev questions. Scored text was the first 60 words of each
reference, normalised per *word* so tokenizers compare. The instruction-tuned models were given their chat template and a
Bangla "answer briefly" instruction. A chat model's preferred style differs from the snippet style of the references, so these
numbers favour base models somewhat. The 2x gap is still far too large to come from style alone.

**Generations (probe log).** The zero-shot TituLM base model writes fluent Bangla but does not stop: it continues with new
"প্রশ্ন: / উত্তর:" pairs and repeats lists. Fine-tuning with an end-of-sequence token is meant to fix exactly that.
Gemma-4-E2B gives clean, hedged, well-formatted answers (markdown bold, bullet lists) that differ in style from the references.
Zero-shot facts were often wrong for every model; for example, the first Bangla play was attributed to Vidyasagar (TituLM,
Gemma-4) or Dwijendralal Ray (Gemma-3).

**Why not 4-bit (QLoRA).** A 3B model in fp16 (6.4 GB) plus LoRA fits a 15 GB T4 with micro-batch 8 at 256 tokens.
4-bit would save memory we do not need, cost speed, and add a bitsandbytes dependency. We therefore did not test bitsandbytes
kernels on this image.

## Training configuration (run M01)

| Setting | Value | Note |
|---|---|---|
| Data | Bangla train only (13,909 rows) | dev used for epoch selection; dev-test never touched |
| Prompt | `প্রশ্ন: {question}\nউত্তর:` and then ` {answer}<eos>` | loss on the answer and eos only (`tests/` checks the mask) |
| LoRA | r 16, alpha 32, dropout 0.05, all attention and MLP projections | as in the starter script |
| Optimiser | AdamW, lr 2e-4, cosine, 3% warm-up, grad clip 1.0, no weight decay | |
| Batch | micro-batch 8 x 4 accumulation = 32 | length-bucketed |
| Length | 256 tokens | about 0.3% of answers truncated; they lose their eos |
| Epochs | 2, adapter saved per epoch | epoch picked by official BERTScore F1 on dev |
| Precision | fp16 weights, fp32 LoRA parameters, autocast and dynamic loss scaling | T4 lacks native bf16 |
| Decoding | greedy, at most 256 new tokens | no repetition penalty in M01 |
| Seed | 42 | |
