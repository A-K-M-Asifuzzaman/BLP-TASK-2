# Why does System C score lower on long references? (exploratory)

**Status: exploratory, 26 December 2026.** Written after the scores were known, on development data already used for several
decisions. No confirmatory test was made, and nothing here changes the registered Phase 2D conditions, slices, gates or
decision rule. Numbers: `scripts/length_analysis.py` → `results/phase2b/length_analysis_dev.json` (stored outputs only, no
model run). Intervals are 95% bootstrap intervals over questions, not corrected for the many comparisons.

## Observation

Answers have a median of 9 words; references 22. "Clean" means the 974 questions without a similar training question or answer.

| Reference words | n | P | R | F1 | F1, clean | Median answer words |
|---|---|---|---|---|---|---|
| 1-5 | 194 | .620 | .664 | .631 | .593 | 4 |
| 6-15 | 466 | .637 | .579 | .598 | .571 | 7 |
| 16-30 | 557 | .601 | .481 | .527 | .506 | 9 |
| 31-60 | 600 | .584 | .442 | .498 | .475 | 13 |
| over 60 | 66 | .577 | .413 | .477 | .471 | 20 |

Most of the drop is in recall (−.25); precision falls by .04. It also appears on clean questions. System C does write longer
answers when the reference is longer, but far less than proportionally.

## What each explanation has going for it

| Possible cause | Evidence | Reading |
|---|---|---|
| **Incomplete answers** | 86% of answers have at most one sentence, against 57% of references. Answers contain 37% of the reference's content words at 1-5 words, 8% at 31-60 | **consistent**, but word overlap misses paraphrases and correct alternative answers |
| **Weak evidence** | the two retrieved examples contain 43% of the reference's content words at 1-5 words, 24% at 31-60. In a joint linear model, evidence is the strongest predictor of F1 on all questions (+.055 per SD [.047, .063]) and still counts on clean ones (+.027 [.018, .037]) | **consistent**. Of the content that is shown, answers use 63% for short references but 26% for long ones |
| **Generation cut off** | 17 of 1,883 answers come near the 160-token cap; all others stopped because the model ended them | **cut-off is ruled out** as the main cause; the model chooses to stop early. Its training answers have a median of 27 words, so short training answers do not explain it. Why it stops early is open |
| **Question complexity** | why/how questions score lowest (.504) and have the longest references (median 37 words); after adjusting for length and evidence the gap is −.020 [−.038, −.004]. The number of words in the question explains almost nothing | **small part at most**; question type is a crude keyword rule |
| **Sensitivity of the metric to length** | on clean questions F1 rises from .439 when the answer is under a quarter of the reference's length to .597 at 1-2 times, then falls to .492 beyond twice, where precision drops to .439. The control that copies a training answer reaches only .482 at the same 1-2 times length | **real, but not the whole story**: matching length helps, and content matters as well |
| **Factual omissions** | of 734 references with a number, 13% of answers contain all of them, 46% contain no number | **suggestive only**; a missing number is not always an error |
| **Hallucination, irrelevant text** | in 26% of those 734 cases the answer gives only different numbers. About 70% of an answer's content words are not in the reference, at every length | **cannot be decided here**. Different wording is not a false statement; this needs human judges |

**Would longer answers be better?** Not in general. For the same question, compare System D, a retrieval-trained model of similar
quality, with C:

| Reference | D's answer at least 1.5 times longer: D − C | D's answer at least 1.5 times shorter: D − C |
|---|---|---|
| over 30 words | +.042 [.029, .056], n = 191 | −.071 [−.096, −.050], n = 122 |
| up to 15 words | −.025 [−.056, .006], n = 132 | −.017 [−.051, .014], n = 151 |

The longer answer scores higher when the reference is long, with no detected benefit when it is short. The system cannot know the reference length
when it answers. This is a comparison between two models, not a controlled change of length.

## Conclusion

The pattern is most consistent with early stopping, limited evidence and a metric that rewards matching length, acting together.
These data cannot separate their causal shares, and a higher score would not show more correct answers.

**For reading Phase 2D later:** 67% of C's answers have fewer than 24 tokens and 87% fewer than 46, so the minimum-length
conditions will change most answers, including those to questions with short references, where longer answers may lose precision. That
is a reason for caution, not for changing the protocol; the registered E0 control and gates already address free length.

## Hypotheses for a later study (not registered, not tested)

1. Gains from longer decoding are confined to questions with long references and are offset on short ones.
2. Better evidence raises scores on long references more than longer decoding does.
3. Longer decoding adds statements that human judges find unsupported.

Each would need its own registration before testing and, because development data have been reused so often, preferably new
questions. Hypothesis 3 needs human judges.
