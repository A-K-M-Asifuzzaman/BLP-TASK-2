# Negative and null results

Kept in one place so that they are not lost behind the final system. Differences are BERTScore F1 with 95% paired-bootstrap
intervals on dev unless stated. "No detected difference" is never a claim of equivalence.

| # | What we tried | Result | What it does and does not show | Source |
|---|---|---|---|---|
| 1 | 3B Bangla LLM + LoRA vs. a 1-epoch mT5-base | +0.0013 [-0.0046, 0.0068] | no detected advantage from the larger model alone | `phase2a/ERROR_ANALYSIS.md` |
| 2 | The fine-tuned model vs. copying the nearest train answer | -0.0169 [-0.0255, -0.0085] | the model-free control wins, through train overlap | `phase2a/ERROR_ANALYSIS.md` |
| 3 | Hugging Face `no_repeat_ngram_size=4` | +0.0023 [-0.0001, 0.0047]; 862 answers changed, some misspelled | counts n-grams in the prompt; unsafe when answers restate the question | `phase2a/ERROR_ANALYSIS.md` |
| 4 | Retrieval-trained LoRA vs. retrieval prompting only (P3) | -0.0043 [-0.0092, 0.0011] | no gain in one configuration, one seed; not that such training cannot work | `phase2b/RESULTS.md` |
| 5 | System C vs. copying the nearest answer, **dev-test** | +0.0039 [-0.0015, 0.0090] | no detected overall advantage; C wins only where train lacks the answer | `phase2b/RESULTS.md` |
| 6 | Shuffled retrieved pairs vs. no pairs | -0.0025 [-0.0068, 0.0020] | few-shot format alone gives nothing | `phase2b/RESULTS.md` |
| 7 | TF-IDF K=4 vs. K=2 (no-overlap slice) | +0.0027 [-0.0018, 0.0073] | no detected gain from more lexical neighbours | `phase2c/RETRIEVAL_RESULTS.md` |
| 8 | Dense K=2 and hybrid K=2 vs. C (no-overlap) | Holm p = 0.058 for both | not significant after correction | `phase2c/RETRIEVAL_RESULTS.md` |
| 9 | Dense K=4 vs. its length-matched control | +0.0043 [-0.0007, 0.0093] | the gain over C cannot be attributed to relevance; not adopted | `phase2c/RETRIEVAL_RESULTS.md` |
| 10 | Dense K=4 vs. C on questions without semantic twins | +0.0002 [-0.0061, 0.0067] | no detected generalisation gain | `phase2c/GENERALIZATION_ANALYSIS.md` |

**Withdrawn or qualified claims**
- "Leakage-safe" training contexts (Phase 2B) holds for lexical near-copies only.
- The provisional factuality scores were labelled by an LLM and drawn from a sample that over-represents easy items. They
  are not evidence of factual quality, and no paper claim uses them.
- Phase 2D (answer length): **no result yet.**

**Failed runs** (lost adapter, out-of-memory, time-outs) are listed in `phase2a/TRAINING_RESULTS.md`, `phase2b/COMPUTE.md`
and `experiments/registry.jsonl`.
