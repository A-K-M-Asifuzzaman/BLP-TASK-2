# Scientific contribution assessment and recommended next experiment

## What is not novel

Retrieval-augmented prompting, LoRA, retrieval-augmented fine-tuning and nearest-neighbour copying are all known
methods. None of them is claimed as a contribution.

## Candidate empirical contributions (Phase 2A + 2B evidence)

| # | Claim | Evidence | Status |
|---|---|---|---|
| 1 | In MultiNativQA-bn, train/test "overlap" is mostly lexical. Only about 6% of dev and dev-test items have a near-identical answer in train, and the copy baseline's whole BERTScore advantage sits in those items plus the "related answer" items. | `OVERLAP_AND_LEAKAGE.md`; holds on dev and dev-test | measured; one caveat: the slices are defined by retrieved-answer similarity |
| 2 | Retrieving 2 train QA pairs into the prompt of a fine-tuned 3B model raises BERTScore F1 by +0.03 on dev, and by +0.02 on items with **no** close train question. It needs relevant evidence: shuffled context gives nothing. | §2 of RESULTS.md | measured on dev and replicated on dev-test (C - A +0.032; none +0.021) |
| 3 | Fine-tuning on a leakage-safe retrieval format adds nothing over prompting with retrieval. | P3 failed | measured (one seed, one epoch, K=2) |
| 4 | BERTScore misranks systems on factuality. The copy baseline has the lowest BERTScore on no-overlap items but ties the best system on factual correctness; retrieval's factual gain (+0.25) is far larger, relatively, than its BERTScore gain. | §4 of RESULTS.md | **provisional**: Claude labels, n = 60, needs human validation |
| 5 | A Hugging Face decoding default (`no_repeat_ngram_size` counting the prompt) silently corrupts Bangla answers; an answer-only ban fixes loops significantly. | Phase 2A | measured |

**Assessment.** Claims 1-3 together answer the research question with measured evidence, on dev and dev-test:
- retrieval helps beyond duplicated answers;
- the gain needs relevant evidence;
- copying only "wins" where the answer is duplicated.

That is a credible *empirical analysis* contribution for a shared-task system paper. It is not a methods paper. Claim 4
is the most interesting, and the one most at risk. It must not appear in a paper until a Bangla-speaking person has
reviewed the labels; ideally two people, with agreement reported. The main limitations are:
- one model family, one seed and one retriever (char TF-IDF);
- K = 2 only;
- the blind test may overlap with train less than dev does.

**Limitation to state in any paper.** The task's references are web snippets of uneven quality, and some are wrong. So
BERTScore against them measures closeness to a snippet, not correctness. That is why claim 4 matters, and also why it
needs human labels.

## Recommended next experiment (one)

**Human-validated retrieval study: stronger evidence retrieval for C, without training.**

1. **Human check first** (no compute). A Bangla-speaking reviewer labels the existing blind sheet. If possible, a second
   reviewer labels 30 items so agreement can be measured. Without this, claim 4 cannot be used and the selection between
   systems rests on BERTScore alone.
2. **Then one controlled inference-only experiment** on dev.
   - Replace the char-TF-IDF retriever with a multilingual dense retriever over question + answer, and compare K = 2
     against K = 4 for system C.
   - Run the same controls: shuffled context, overlap slices, and the "context lacks reference" slice.
   - Pre-register success as a no-overlap BERTScore gain over the current C **and** no loss in human-rated factuality on
     a fresh 60-item blind sheet.

   Why this one: the evidence says the *evidence*, not further fine-tuning, drives the gain (P3 failed; C - C-shuf =
   +0.034). The no-overlap slice, where lexical retrieval returns only loosely related pairs, has the most room to
   improve. Compute: Mac inference only, about 2-3 hours, **0 Kaggle GPU-hours**. A dense-retriever index over 13,909
   train pairs builds on CPU in minutes.

Not recommended now:
- **More epochs or K=3 for retrieval fine-tuning:** P3 gives no reason to expect a gain.
- **A copy-when-confident hybrid:** it would raise the score by exploiting duplicated answers. That is permitted, but it
  is the behaviour this study is meant to separate from real generalisation. If it is ever used for a leaderboard
  submission, report it separately.
