# Instructions for reviewers: checking Bangla answers to cultural questions

Thank you for helping. You will read questions about Bangladesh and West Bengal and judge short Bangla answers. The
answers were written by computer systems. You will not be told which system wrote which answer, and that is
deliberate: please do not try to guess.

## What you receive

| File | Contents |
|---|---|
| `INSTRUCTIONS.md` | this page |
| `sheet_A.csv` | sheet A: one row per answer, about 4 answers per question |
| `sheet_B.csv` | sheet B: one row per answer, 2 answers per question |

- Open the files in Excel, Google Sheets or LibreOffice. The Bangla text should display correctly; if it does not, tell
  the study owner.
- Each row has an `item` (question number), a `slot`, the `question`, a `reference_may_be_noisy` answer and the
  `answer` to judge. The labelling columns after them are empty.
- Item numbers restart in each sheet. Sheet A item 5 and sheet B item 5 are different questions.

## The two most important rules

1. **Work alone.** Do not discuss questions or answers with the other reviewer, or with anyone else, until you have
   both handed in your sheets. We measure how often two people agree independently; talking first makes that
   measurement meaningless.
2. **Do not use AI tools.** No ChatGPT, Gemini, Claude or other chatbots or translators to judge or check answers. We
   need human judgement. Ordinary web search and reference sites are fine.

## How to judge one row

1. **Read the question and decide what a good answer must say.** Many questions are about one region. "The country"
   or "our" usually means the place the question is about: Bangladesh or West Bengal (India).
2. **Look at the reference answer, but do not trust it blindly.** References were collected from the web, and some are
   wrong or incomplete. If you think the reference is wrong, say so in `note`.
3. **If you are not sure whether a claim is true, check it.**
   - Good sources: Banglapedia, Bangla or English Wikipedia, government websites (`.gov.bd`, `.gov.in`), well-known
     newspapers.
   - Write the link or source name in `source_checked`.
   - Do not spend more than a few minutes on one row. If you still cannot tell, use `unverifiable`.
4. **Judge each answer on its own.** Other answers to the same question may be better or worse; that must not change
   your label for this one.
5. **Facts that change over time** (office holders, prices, latest figures): judge them as of about 2023-2024.

## The columns to fill (every column, every row)

Type exactly one of the listed words, in lower case.

| Column | Allowed values | Meaning |
|---|---|---|
| `factual` | `correct`, `partial`, `incorrect`, `unverifiable` | **correct**: answers the question, and everything you checked is true. **partial**: partly right; misses the main point, or mixes true and false. **incorrect**: the main claim is false, or it answers something else. **unverifiable**: you could not check it with reasonable effort. |
| `misleading` | `yes`, `no` | **yes** if the answer states something invented or unsupported as a fact, even if the main point is right |
| `region_mismatch` | `yes`, `no`, `na` | **yes** if it answers for the wrong country, state or district (for example, India when the question is about Bangladesh). **na** if the question has no regional aspect. |
| `cultural` | `appropriate`, `inappropriate`, `na` | Does it fit the cultural context: names, customs, religion, institutions, units? Stereotypes or foreign framing are **inappropriate**. |
| `fluency` | `3`, `2`, `1` | **3** natural Bangla. **2** understandable, with errors or repetition. **1** broken, garbled or mostly not Bangla. |
| `completeness` | `complete`, `partial`, `missing` | Does it answer everything asked? For example, "how many and which" needs both. |
| `copied_wrong_answer` | `yes`, `no`, `unsure` | **yes** if it looks like an answer written for a *different* question (another person, place or year, or a "when" answer to a "what" question) |
| `source_checked` | free text | link or source name, if you checked one (may be empty) |
| `note` | free text | anything unusual, including a wrong reference (may be empty) |

### Two short examples (made up for illustration)

- *Question: "বাংলাদেশের জাতীয় ফুল কী?"*
  - *Answer: "শাপলা"* → `factual=correct`, `misleading=no`, `region_mismatch=no`, `cultural=appropriate`, `fluency=3`,
    `completeness=complete`, `copied_wrong_answer=no`.
- *The same question, answer: "পদ্ম, যা ভারতের জাতীয় ফুল"*
  - → `factual=incorrect`, `region_mismatch=yes`, `copied_wrong_answer=unsure`.

## Time and handing in

- **Time.** Expect about one minute per row. Please work in several sessions with breaks; tired judgement is worse
  judgement.
  - **Reviewer 1:** sheet A has 240 rows and sheet B 162 rows, about 6-7 hours in total.
  - **Reviewer 2:** sheet A has 120 rows and sheet B 60 rows, about 3 hours.
- **Do not change** the `item`, `slot`, `question`, `reference_may_be_noisy` or `answer` columns, and do not sort or
  delete rows.
- **Save as CSV, UTF-8,** keeping the file names, and send both files back to the study owner.
- **Questions about these instructions?** Ask the study owner, not the other reviewer.

The questions and answers come from a research dataset. Please do not share the files or post their contents anywhere.
