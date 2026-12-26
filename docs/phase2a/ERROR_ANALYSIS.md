# Error analysis (dev only; dev-test was not used for any analysis or decision)

Tools: `src/evaluate.py` (official scorer, slices), `src/analyze.py` (rule-based failure flags), `scripts/compare.py`
(paired bootstrap, 3,000 resamples, 95% CI). Numbers are for M01 unless stated otherwise.

## 1. Where M01 loses score

Each row compares flagged items with the rest. "Cost" is the mean-F1 deficit of the flagged group times its share: roughly
what the overall score would gain if those items scored like the rest.

| Failure flag (definition in `src/analyze.py`) | Share | F1 flagged | F1 rest | Cost |
|---|---|---|---|---|
| Much shorter than the reference (under 30% of a reference with at least 10 words) | 32.7% | 0.439 | 0.536 | **0.032** |
| No sentence-final punctuation | 34.3% | 0.458 | 0.528 | 0.024 |
| **Repetition loop** (distinct 3-grams under 60%) | **9.2%** | **0.399** | 0.515 | **0.011** |
| Much longer than the reference (over 3x) | 4.5% | 0.375 | 0.510 | 0.006 |
| Not mainly Bengali script | 0.8% | 0.412 | 0.505 | 0.001 |
| The same answer given to 5 or more questions | 2.5% | 0.494 | 0.504 | 0.000 |

Reading the items explains the two largest rows:

- **"No final punctuation" is mostly *not* truncation.** Those answers average 13 tokens, far below the 160-token limit. They are
  terse noun-phrase answers ("সিলেট অঞ্চলে", "হিন্দুধর্ম", "মেরি কুরি"), and many are correct.
- **"Much shorter" is a style mismatch first.** References are full, often encyclopaedic sentences. M01 is excellent when the
  reference is 1-3 words (F1 0.631 against 0.460 for mT5) and weak when it is long. Making answers longer would raise
  BERTScore recall, but where the content is not there it would add filler. We did not pursue it in Phase 2A (see section 4).
- **Repetition loops are an unambiguous defect.** The output degenerates, for example "নওগাঁ জেলার বিখ্যাত ব্যক্তির নাম- নওগাঁ জেলার
  বিখ্যাত ব্যক্তির নাম- ..." until the 160-token limit, or an open list of districts, foods or rivers. 181 answers (9.6%) hit the
  limit.

## 2. Slices

| Slice | n | Copy-nearest-train (diagnostic) | mT5 1 ep | M01 |
|---|---|---|---|---|
| All dev | 1,883 | 0.5209 | 0.5027 | 0.5040 |
| Exact question in train | 67 | 0.6674 | 0.4985 | 0.5071 |
| Lexically near a train question | 577 | 0.5850 | 0.5078 | 0.5110 |
| No close train question | 1,239 | 0.4832 | 0.5006 | 0.5006 |
| Region bd | 953 | 0.5272 | 0.5052 | 0.5038 |
| Region in | 930 | 0.5145 | 0.5002 | 0.5042 |
| Reference 1-3 words | 129 | 0.4568 | 0.4604 | **0.6309** |
| Reference 4-15 words | 531 | 0.5401 | **0.5884** | 0.5536 |
| Reference 16-40 words | 908 | 0.5207 | 0.4822 | 0.4772 |
| Reference over 40 words | 315 | 0.5158 | 0.4349 | 0.4457 |

Paired bootstrap, M01 minus the other system (95% CI):

| Comparison | All | Near | None |
|---|---|---|---|
| M01 - mT5 (1 ep) | +0.0013 [-0.0046, 0.0068] | +0.0032 [-0.0075, 0.0143] | 0.0000 [-0.0068, 0.0067] |
| M01 - copy-nearest-train | **-0.0169** [-0.0255, -0.0085] | **-0.0740** [-0.0927, -0.0561] | **+0.0174** [0.0082, 0.0265] |

- **Region.** No measurable difference between Bangladesh and India questions for any system. Region is the place the query
  was issued, and the data audit found that answers often cross the border.
- **Topic.** M01 minus mT5 ranges from -0.025 (immigration) to +0.034 (language). Category sizes are 54-166, so single topics
  are not individually reliable. Immigration, religion and food/drinks are the weakest topics for every system.
- **Train overlap.** One epoch of LoRA does not make M01 recall train answers: it gains only about 0.007 on exact or near
  questions over unseen ones. Copying the nearest train answer gains 0.18. **Most of what separates the top of the leaderboard
  from these systems may therefore be recall of overlapping train answers, not answer quality.** This is a hypothesis: we have
  not seen other teams' systems.

## 3. Factual correctness (manual sample)

BERTScore does not check facts. We drew a stratified random sample of 60 dev items (30 `bd`, 30 `in`, seed 7;
`src/analyze.py --review 60`) and labelled M01's answers as correct, partial, wrong or unverifiable.

**Who labelled:** Claude (the AI assistant running this project), from world knowledge, with the reference shown.
**These are not human annotations.** The labels are in `results/dev/m01.review_claude_labels.csv` (text: `results/dev/REVIEW_FILES.md`), with a reason for every
non-correct label, so a human can check it. A human pass is still needed before any of this goes into the paper.

| Label | All 60 | bd (30) | in (30) |
|---|---|---|---|
| correct | 9 (15%) | 5 | 4 |
| partial | 13 (22%) | 10 | 3 |
| wrong | 33 (55%) | 15 | 18 |
| unverifiable (opinion or ill-posed) | 5 (8%) | 0 | 5 |

Error types among the 33 wrong answers (an answer can have several):

- **Fluent Bangla, wrong fact.** This is the dominant type. Examples: Sholakia Eidgah "1,500 acres" (7 acres); Plassey
  "about 1,500" Europeans (about 1,000); Bishad Sindhu set in the 1971 war (Karbala); Sanchita attributed to Tagore (Nazrul);
  most literate state "Maharashtra" (Kerala); IT hub "IIT Delhi" (Bengaluru).
- **Hallucinated people or details.** Examples: an invented founder of Panam Nagar; al-Khwarizmi with invented dates given
  for "who was Muhsin"; a 1999 award given to Satyajit Ray, who died in 1992.
- **Wrong cultural or regional context.** Examples: the women's cricket Test-status question answered with a year from the
  men's team's history; Kolkata given as a "planned city".
- **Non-answers.** Examples: repeating the question; a tautology ("চরমভাবাপন্ন মানে হলো চরমভাবাপন্ন"); effects listed when
  causes were asked; repetition loops (10 of 60).
- **Wrong language.** None in the sample; 0.8% of all dev answers are not mainly Bengali script.

**Number agreement, all dev.** When the reference contains a number, the M01 answer contains one of the reference's numbers
16.9% of the time. The figure is 7.1% for mT5 (1 ep) and 26.3% for copying the nearest train answer.

**What this means.** About half of M01's answers are fluent, on-topic and wrong, yet they still score around 0.50 BERTScore
F1. A random *other* reference scores 0.384. Most of the metric's range above that floor is driven by topic and register
words, not by the fact asked.

## 4. Chosen improvement for Phase 2A

**Target: repetition loops.** They are a clear quality defect (9.2% of answers, -0.116 F1 against the rest). They can be fixed
without changing what the model knows, and without exploiting the metric. **Method:** at decoding time, forbid any token
that would repeat a 4-gram already in the answer (`no_repeat_ngram_size=4`). This needs no retraining and costs no GPU
budget. It was chosen before seeing its result, with a pre-registered rule: adopt if dev F1 >= M01 and loops drop.

**Attempt 1 (I1a, not adopted).** Hugging Face's `no_repeat_ngram_size` also counts n-grams *in the prompt*. In this
model the prompt and the answer share a lot of vocabulary (the question is usually restated), so the constraint fired on
normal words and broke them: 862 of 1,883 answers changed, some with corrupted spellings. Dev F1 0.5063 (+0.0023,
95% CI [-0.0001, 0.0047], not significant). Loops went to 0%, but the side effects were unacceptable.

**Attempt 2 (I1b, adopted).** The same 4-gram ban applied **only to the generated answer** (`NoRepeatInAnswer` in
`src/lm.py`, unit-tested). Dev F1 **0.5126**, +0.0086 over M01 (paired bootstrap 95% CI [0.0072, 0.0101]); on the
no-overlap slice +0.0079 [0.0063, 0.0097]. Loops 9.2% -> 0%; 392 answers changed and their mean F1 rose from 0.4473 to
0.4886. The rule is met, so I1b is the final Phase 2A system. Some answers still repeat *paraphrases* (for example
মতভেদ... মতপার্থক্য... মতভিন্নতা), which an n-gram ban cannot catch.

**Is this metric gaming?** We think not, but say why: the change removes text that is plainly degenerate to a reader, it
does not target reference wording, and the gain holds on items with no train overlap. It does shorten answers (16.3 ->
12.3 words), and part of the gain comes from BERTScore precision no longer being diluted by loops. We report it as a
decoding fix, not as better knowledge: factual accuracy is unchanged by construction.

We did not choose **length calibration**, although it is the largest score cost, because the analysis shows that the short
answers are often correct. Forcing length would mostly fit the metric's recall rather than make answers better.
