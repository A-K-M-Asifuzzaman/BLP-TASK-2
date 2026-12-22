# Scientific findings of Phase 2A

Each item is labelled by the kind of claim it is. Only the third group could support a paper contribution, and each one
there still needs the check listed with it. All numbers are measured in this repository (see `experiments/registry.jsonl`);
"dev" means the official dev split, which was never trained on.

## 1. Engineering results (useful, not research claims)

- **The official scorer is reproducible across devices.** Identical BERTScore F1 on Mac CPU, Mac MPS and Kaggle T4 for a
  fixed regression input (0.446109). The encoder revision is pinned (`9ce791f`).
- **A 3B decoder fine-tunes on free 2xT4 in about 12 minutes per epoch** (LoRA r16, fp16 base with fp32 adapters, DDP,
  length-bucketed batches). The T4 has no native bf16; fp16 with GradScaler ran without overflow.
- **Kaggle charges a 2xT4 session at about twice wall time.** A 47-minute run was charged 1.46 h.
- **The tokenizer's default decode clean-up corrupts Bangla references.** It deletes real spaces before punctuation;
  103 of 1,883 dev references did not round-trip. It must be turned off when decoding generated answers.
- **Mac MPS inference reproduces T4 inference.** 233 of 240 sampled answers were identical; F1 0.4962 vs 0.4963.

## 2. Reproduced (partly) baseline

- The official mT5 baseline trained for **1 of its 5 epochs** (budget) gives dev 0.5027 and dev-test 0.4903, against the
  organisers' reported 0.5081 (split not stated on the leaderboard). This is a **partial** reproduction, not a reproduction.
- Our first LoRA model (M01, dev 0.5040) does **not** beat this 1-epoch mT5: +0.0013 on dev (95% CI [-0.0046, 0.0068]),
  -0.0037 on dev-test ([-0.0074, 0.0005]). With the decoding fix (I1b) it is ahead on dev-test by +0.0044 ([0.0008, 0.0085]).
  A 3B LLM trained for one epoch is, by this metric, tied with a small seq2seq baseline.

## 3. New empirical findings (candidates for the paper)

**F1. Train overlap decides who wins.** 34% of dev questions have an exact or lexically near (char TF-IDF >= 0.8) train
question; 286 dev references occur verbatim in train. Copying the nearest train answer (no model) scores 0.5209 on dev,
**above** M01. Split by overlap, the order flips: on near-overlap items copying wins by 0.074, on no-overlap items M01 wins
by 0.017 (both significant). M01 itself gains almost nothing from overlap (exact 0.5071, near 0.5110, none 0.5006).
**Replicated on dev-test:** copying scores 0.5232, beating I1b by 0.028 overall and by 0.074 on near-overlap items (both
significant). On no-overlap items I1b is ahead by +0.0045, but that is not significant (CI [-0.0026, 0.0108]).

**F2. The metric's floor is high and its range narrow.** Answering with the question itself scores 0.446; a random other
reference scores 0.384; an empty answer scores 0. All systems we measured, and the public leaderboard (16 entries, top
0.5837, median 0.562, read 2026-12-22), lie within about 0.14 of the question-copy floor. Small differences therefore
need paired significance tests; we use a paired bootstrap throughout.

**F3. Factual accuracy is low and the metric hardly sees it.** On a stratified 60-answer sample of M01, 9 were correct,
13 partial, 33 wrong and 5 unverifiable. *Caveat:* these labels were made by Claude, not by a human, and must be
checked by a Bangla speaker before any paper use.

**F4. Hugging Face's `no_repeat_ngram_size` is unsafe for prompt-conditioned QA.** It counts n-grams in the prompt too.
Because answers restate the question, it fired on ordinary words: 862 of 1,883 answers changed, some with broken
spellings. The gain was not significant (+0.0023, CI [-0.0001, 0.0047]).

**F5. An answer-only n-gram ban removes repetition loops and improves the score significantly.** The same 4-gram ban
applied only to generated tokens: loops 9.2% -> 0%, dev F1 0.5040 -> 0.5126 (+0.0086, CI [0.0072, 0.0101]); +0.0079 on
no-overlap items. Only 392 answers changed. This is a decoding fix; it does not change what the model knows, and
part of the gain comes from shorter answers raising precision. **Replicated on dev-test:** +0.0081 [0.0071, 0.0092];
+0.0093 on no-overlap items.

## 4. Unverified hypotheses (do not claim)

- **H1. The top leaderboard entries rely heavily on train recall.** Their ROUGE-2 and BLEU are 3-4x ours at similar
  BERTScore precision, which fits copying train answers, but we cannot see their systems.
- **H2. More epochs would close the gap to the leaderboard.** Train loss flattened after about 100 updates; a second
  epoch was not tested on dev.
- **H3. Retrieval of train QA pairs would help mainly on overlap items.** This is the Phase 2B proposal; F1 motivates it,
  but it is untested.

## What is not a contribution

The base model choice, LoRA, and the decoding settings are standard. A paper built on Phase 2A alone would be a
system description whose analysis contributions are F1-F5 together with the honest comparison to a copy-train control.
