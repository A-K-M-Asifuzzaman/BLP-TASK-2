# Factuality review rubric (Phase 2B)

**Sheet:** `results/phase2b/review/sheet.csv`. This file is not in git because it contains dataset text. Rebuild it with
`scripts/build_review.py`.

Each row shows:
- one dev question,
- its reference answer, which can be noisy,
- 2-3 answers in random order.

The reviewer does not know which system wrote which answer; the mapping is in `key.json`. Do not open `key.json` until
all labels are done.

Judge each answer against what is true. Use the reference as a hint only. If the reference looks wrong, say so in the
note.

## Fields (one row per answer in `labels.csv`)

**factual**
- `correct`: answers the question, and every claim checked is true.
- `partial`: answers part of the question correctly, or is true but misses the main point, or mixes true and false
  claims.
- `incorrect`: the main claim is false, or the answer addresses a different question.
- `unsupported`: cannot be verified from general knowledge and the reference. Examples: local prices, schedules,
  personal or time-dependent facts.

**cultural**
- `appropriate`: fits the Bangladeshi or Indian-Bengali context the question implies (places, customs, institutions,
  units, names).
- `inappropriate`: wrong country or region, foreign context, or a stereotype.
- `na`: the question has no cultural or regional aspect.

**language** (Bangla quality)
- `3`: fluent and natural.
- `2`: understandable, with errors or awkward or repeated phrasing.
- `1`: broken, garbled, or mostly not Bangla.

**note**: free text. Note in particular when an answer copies another question's answer word for word.

## Provenance

Labels written by Claude are saved as `labels_claude_PROVISIONAL.csv`. They are **provisional** until a person who
reads Bangla has checked them. Human labels go in `labels_human.csv`. The summary script reports the two separately and
never mixes them.
