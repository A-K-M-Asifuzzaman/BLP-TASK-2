# Dense retriever selection (train-only, before any dev generation)

## Candidates

All candidates were screened for documented Bangla support, an open licence and local (Mac MPS) feasibility.

| Model | Revision | Bangla support | Licence | Pooling / prefix | Status |
|---|---|---|---|---|---|
| `intfloat/multilingual-e5-base` | `d128750597153bb5987e10b1c3493a34e5a4502a` | bn among ~100 training languages (model card) | MIT | mean; "query: " / "passage: " | evaluated |
| `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` | 100+ languages incl. bn (model card) | MIT | CLS; no prefix | evaluated |
| `intfloat/multilingual-e5-small` | `614241f6…` | same family as e5-base | MIT | mean | not run: the base model was affordable |
| `sentence-transformers/LaBSE` | `836121a0…` | bn | Apache-2.0 | | not run: built for bitext matching, not QA retrieval |

## Diagnostics

The diagnostics use the train split only (`scripts/dense_index.py diagnose`, results in
`results/phase2c/retriever_diagnostics.json`).
- **Queries:** 2,000 random train questions (seed 7). The pool is the rest of train, with the query row and rows with
  the same normalised question removed.
- **`ans_bs2`:** for each query, the highest official BERTScore F1 between one of the top-2 retrieved answers and the
  query's own answer. It measures how useful the evidence is for the actual answer.
- **`para_r2`:** recall@2 of a *paraphrase partner*, a train row with a different question but an answer TF-IDF cosine
  ≥ 0.8. 511 queries have one.
- **`none_like`:** the 1,337 queries whose lexical top-1 question cosine is below 0.8. These mimic the dev no-overlap
  slice.

| Retriever (field indexed) | ans_bs2 all | ans_bs2 none-like | para_r2 | para_r2 none-like | Encode time, 13.9k passages |
|---|---|---|---|---|---|
| char TF-IDF (question) = C | 0.5533 | 0.5223 | 0.374 | 0.296 | <1 s |
| e5-base (question) | 0.5742 | 0.5475 | 0.501 | 0.468 | 16 s |
| **e5-base (question + answer)** | **0.5896** | **0.5638** | **0.568** | **0.558** | 76 s |
| bge-m3 (question) | 0.5808 | 0.5559 | 0.530 | 0.517 | 46 s |
| bge-m3 (question + answer) | 0.5787 | 0.5580 | 0.538 | 0.539 | 248 s |

## Rule and choice

**Rule** (fixed before the table was read): the highest `ans_bs2_none_like`; ties within 0.005 go to the smaller model.

**Choice: e5-base, indexing question + answer.**
- It is highest on all four columns, and about 3× faster to encode than bge-m3.
- Indexing the train answer is legitimate: train answers are the evidence. The dev query is still the question alone.

## Caveats

- `ans_bs2` uses the official scorer, so the choice favours evidence that scores well under the metric. That is intended
  for this task, and it is not the same as factual relevance.
- The diagnostic gain (+0.04 none-like `ans_bs2` over TF-IDF) is an upper bound on what the generator can use. The dev
  experiment is the test.
- Retrieval differs a lot between methods. The dense and TF-IDF top-2 share only 35% of IDs on dev (hybrid shares 59%
  with TF-IDF).
