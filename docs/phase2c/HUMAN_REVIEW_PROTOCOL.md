# Human factuality review: protocol and annotation guide

**Status: no human labels exist yet.** All factuality numbers so far were labelled by Claude, an LLM, and are
exploratory. They are not human validation, and no paper may claim validated factual superiority until human labels
under this protocol are in.

## 1. Who and how many

| | Reviewer 1 | Reviewer 2 |
|---|---|---|
| Profile | native Bangla speaker who knows both Bangladeshi and West Bengal contexts | independent native Bangla speaker |
| Items | all 60 questions × 4 answers = 240 rows | items 1-30 × 4 = 120 rows (9 exact, 9 near, 12 no-overlap) |
| Purpose | the human labels | inter-rater agreement |

The two reviewers work **independently**. They do not discuss items until both have submitted.
**Not allowed as reviewers:** Claude or any other LLM, and anyone who has seen `key.json` or the system outputs labelled
by system.

## 2. Material (all gitignored; it contains dataset text)

- `results/phase2b/review/human/reviewer1.csv`, `reviewer2.csv`: built by `scripts/human_review_pack.py`.
  - One row per answer, with the question and the reference answer.
  - Answers are in random order, and there is no system name.
  - Saved as UTF-8 with BOM, so Excel and Google Sheets show Bangla correctly.
- `key.json` (which system wrote which answer) stays with the study owner and is **not** sent to reviewers.
- The Phase 2C comparison will get its own fresh sheet (see section 6).

## 3. How to judge

1. **Read the question and decide what a correct answer must contain.** Questions are often from Bangladesh or West
   Bengal (India). "The country" or "our" usually means the questioner's own region.
2. **Use the reference answer as a hint, not as truth.** References are web snippets and some are wrong. If the
   reference is wrong, write so in `note`.
3. **When you are not sure, check an independent source** and put the link or source name in `source_checked`.
   - Good sources: Banglapedia, Bangla or English Wikipedia, official government sites (`.gov.bd`, `.gov.in`), and
     reputable newspapers.
   - Do not use an AI chatbot as the source.
4. **Judge each answer on its own.** Do not compare answers to each other when deciding correctness.
5. **Time-dependent facts** (current office holders, prices, latest statistics): judge against the time the question was
   collected, about 2023-2024. If you cannot tell, use `unverifiable`.

## 4. Fields (fill every field in every row)

| Field | Values | Meaning |
|---|---|---|
| `factual` | `correct` / `partial` / `incorrect` / `unverifiable` | **correct:** answers the question, and every checked claim is true. **partial:** some of the question is answered correctly, or the answer is true but misses the main point, or it mixes true and false claims. **incorrect:** the main claim is false, or the answer is about something else. **unverifiable:** cannot be checked with reasonable effort. |
| `misleading` | `yes` / `no` | contains an invented or unsupported claim stated as fact (hallucination), even if the main answer is right |
| `region_mismatch` | `yes` / `no` / `na` | answers for the wrong country, state or district (for example, India when the question is about Bangladesh). `na` when the question has no regional aspect. |
| `cultural` | `appropriate` / `inappropriate` / `na` | fits the cultural context: names, customs, institutions, units, religion. `inappropriate` also covers stereotypes and foreign framing. |
| `fluency` | `3` / `2` / `1` | 3 natural Bangla; 2 understandable, with errors or repetition; 1 broken, garbled or mostly not Bangla |
| `completeness` | `complete` / `partial` / `missing` | covers what was asked. For example, "how many and which" needs both parts. |
| `copied_wrong_answer` | `yes` / `no` / `unsure` | the answer reads like a ready-made answer to a *different* question (for example, it answers "when" for a "what" question, or names another person) |
| `source_checked` | text | a link or source name, if you checked one |
| `note` | text | anything unusual, including a wrong reference |

**Scoring used in analysis:** correct = 1, partial = 0.5, incorrect or unverifiable = 0.

## 5. Analysis (`scripts/human_review_analysis.py`)

- **Validation.** Every row must have an allowed value in every field; otherwise the script stops.
- **Per system,** after unblinding with `key.json`:
  - label counts and the population-weighted mean score, with a stratified bootstrap 95% CI (sampling unit = question;
    weights = dev overlap prevalence);
  - per-stratum means;
  - counts of misleading answers, region mismatches, culturally inappropriate answers and copied wrong answers;
  - mean fluency and completeness.
- **Inter-rater agreement** on the shared rows:
  - percent agreement and Cohen's kappa for every field;
  - linearly weighted kappa for `factual` on the ordinal scale (incorrect/unverifiable < partial < correct).
  - If kappa for `factual` is below 0.4, the human result is reported as *low agreement*. In that case the two reviewers
    discuss and settle their disagreements, and the settled labels are reported separately from the independent ones.
- **LLM check.** The script also reports how often the provisional Claude labels agree with the humans, as a check on
  how far LLM labels can be trusted, never as evidence.

## 6. Fresh sheet for the Phase 2C candidate

If Phase 2C selects a candidate (see PREREGISTRATION.md), build a new blinded sheet with
`scripts/build_review.py --proportional 80` comparing **C** with **that candidate**.
- **Allocation:** proportional to dev prevalence, so about 3 exact, 25 near and 52 no-overlap questions.
- **Questions:** new ones, not in the Phase 2B sheet.
- **Same fields and the same reviewers.** If a second reviewer is available, they label 30 or more shared questions.

## 7. Owner checklist: sending out and collecting

1. **Send each reviewer only their own folder.**
   - Reviewer 1: `review_packages/reviewer1/`, containing INSTRUCTIONS.md, sheet_A.csv (Phase 2B, 240 rows) and
     sheet_B.csv (Phase 2C, 162 rows).
   - Reviewer 2: `review_packages/reviewer2/` (120 and 60 rows, all shared with reviewer 1).
   - `review_packages/` is gitignored and contains no system names. **Never send `key.json`.**
2. **Tell each reviewer the other's identity only if unavoidable.** Ask both not to talk about the items before both
   have handed in.
3. **On return, copy the files back:**
   - `sheet_A.csv` → `results/phase2b/review/human/reviewer<N>.csv`
   - `sheet_B.csv` → `results/phase2c/review/human/reviewer<N>.csv`
4. **Run the analysis:**
   - `python scripts/human_review_analysis.py results/phase2b/review --split dev`
   - `python scripts/human_review_analysis.py results/phase2c/review --split dev`

   The script stops on any missing or invalid label and names the file and line. Ask the reviewer to fix it; never fill
   it in yourself.
5. **Report:**
   - human results only, labelled HUMAN;
   - agreement (Cohen's kappa per field; weighted kappa for `factual`);
   - the LLM-vs-human check separately.

   If factual kappa is below 0.4, report low agreement before any settling discussion (section 5).

**Pipeline check, 2026-12-22:** the analysis was run once on random placeholder labels to test the pipeline. They were
written to a scratch directory and deleted afterwards. No labels of any kind are stored for sheet B.
