# Train/dev overlap, answer access, and the leakage-safe retrieval corpus

## 1. Answer-access assumptions of the official task

Source: the official README at commit `de491fe` and docs/phase2a/OFFICIAL_RULES.md.

- Any pre-trained model and any public data may be used, provided the system paper describes them. The MultiNativQA
  **test** split is the dev-test set and **must not be used for training**.
- **Train question-answer pairs are ordinary training data.** Nothing restricts how a system uses them. Fine-tuning on
  them, or retrieving them at inference time, are both training-data use and both are permitted. The submission form asks
  whether data beyond MultiNativQA train/dev was used. Retrieval over train needs no "yes" there, but the paper must
  describe it.
- Dev may also be used as training data. **We do not use dev as retrieval evidence or as training data in Phase 2B**,
  so that dev stays a clean selection set. Dev-test answers are never read except by the scorer.
- The blind test will contain questions only. At test time, retrieval can use train (and, by the rules, dev) answers.
  It can never use the test set's own answers.

Consequence: copying a train answer when a test question repeats a train question is **allowed**. The interesting
question is not whether it is permitted but **what a score gained this way measures**.

## 2. What the overlap is made of

Classes from `scripts/audit_data.py`: exact = identical normalised question in train; near = char TF-IDF cosine of at
least 0.8. Answer similarity is char TF-IDF cosine between the dev reference and the best-matching train answer: same
(at least 0.8), related (0.5-0.8), different (below 0.5). Source: `results/phase2b/retrieval_audit.json`.

| Overlap type | dev | dev-test |
|---|---|---|
| exact question, same answer | 15 | 45 |
| exact question, related answer | 20 | 19 |
| exact question, different answer | 32 | 59 |
| near question, same answer | 92 | 192 |
| near question, related answer | 76 | 134 |
| near question, different answer | 409 | 891 |
| no close train question | 1,239 | 2,327 |

Only **107 dev items (5.7%)** have a train row with a near-identical answer. On dev-test the figure is 237 (6.5%). Most
"near" overlap is lexical: a similar question with a different answer. In train itself, 213 normalised questions occur
more than once (426 rows); 70 of these groups have near-identical answers.

**Manual inspection** of 14 sampled pairs (by Claude; provisional):

- **Exact question, "different" answer.** Usually the same facts in other words, for example the same place or the same
  number from another source. Copying would often be factually right while scoring only moderately.
- **Near question, different answer.** Often a *genuinely different* question that shares words. Examples: India's vs
  the world's largest wetland, one vs two novels by an author, what a festival is vs when it is held. Copying gives a wrong
  answer here. Some train answers are themselves false.
- **Near question, same answer.** Paraphrases of the same question that carry the identical answer text. This pattern
  fits answers collected as web snippets (the NativQA collection method); the mechanism is inferred, not verified.

**Where the copy baseline's advantage comes from** (dev BERTScore F1, I1b vs copy-nearest). Caveat: these slices are
defined by how close the retrieved answer is to the reference, so the copy baseline wins on the "same" slices partly by
construction. The informative rows are the "different" ones.

| Slice | n | I1b | Copy |
|---|---|---|---|
| exact, same answer | 15 | 0.540 | 0.954 |
| near, same answer | 92 | 0.548 | 0.959 |
| exact, related answer | 20 | 0.487 | 0.719 |
| near, related answer | 76 | 0.545 | 0.679 |
| exact, different answer | 32 | 0.515 | 0.501 |
| near, different answer | 409 | 0.511 | 0.483 |
| none | 1,239 | 0.509 | 0.483 |

Copying beats the model **only where train already contains (nearly) the reference answer**, which is about 11% of dev.
Everywhere else the model is better. The Phase 2A statement "copying beats the model on near-overlap items" is therefore
driven by answer duplication, not by question similarity as such.

## 3. Leakage-safe retrieval corpus (`scripts/build_rag.py`)

- **Retriever.** The same char TF-IDF over normalised questions as the copy baseline. For each question it takes the
  top 50 train candidates and keeps the first K that pass the filter.
- **Training contexts.** The filter drops:
  - the row itself;
  - any row with the same normalised question, whatever its answer;
  - any row whose answer has cosine of at least 0.8 with the target answer, whatever its question.

  Together these remove every near-duplicate group whose reference would give the model its target. Paraphrased or
  related questions with a *different* answer are kept as legitimate evidence. This is leave-one-group-out, with the
  group defined around each target: grouped cross-fitting with one fold per group.
- **Dropped candidates:** 13,909 self, 426 same-question and 4,703 answer-leak. Every train row still has 3 contexts.
- **Dev / dev-test contexts.** Plain top-K from train. References are never read to build them.

| Audit (max answer cosine between any context answer and the target) | train | dev | dev-test |
|---|---|---|---|
| Share at least 0.8 (a near-identical answer in the context) | **0.0%** | 13.0% | 15.7% |
| Median | 0.22 | 0.25 | 0.26 |
| Median top-1 question similarity | 0.71 | 0.73 | 0.74 |

Training contexts are as *relevant* as test-time contexts (similar question similarity). They just never contain the
target. A model trained this way cannot learn "copy the context verbatim" from leaked targets. At test time it still
meets the 13% of cases where the context does contain the answer.

**Reproducibility.** Rebuilding contexts on Kaggle (Python 3.13, different numeric libraries) did **not** give
byte-identical files: near-ties sort differently. The audited train contexts are therefore shipped to Kaggle as row
indices (`configs/rag_train_ctx.json.gz`, no dataset text), and the kernel asserts that the rebuilt file's SHA-256
matches the audited build (`b76ea7cf...`). `tests/test_pipeline.py::test_rag_train_contexts_are_leakage_safe` checks the
filter on every train row.
