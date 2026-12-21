# Data audit

Source: starter repo `de491fe8`, files hashed in `configs/data_manifest.json`. Numbers come from `scripts/audit_data.py`
and are stored in `results/data_audit.json`. "Hand-checked" marks observations from reading samples, which are not counts.

## Size and schema

Counts match the documentation exactly. All rows have `id, lang, region, category, question, answer`; ids are unique and disjoint.

| | Train | Dev | Dev-test |
|---|---|---|---|
| Rows | 13,909 | 1,883 | 3,667 |
| Region `bd` / `in` | 7,018 / 6,891 | 953 / 930 | 1,521 / 2,146 |
| Question words, median | 5 | 5 | 5 |
| Answer words, median | 27 | 22 | 31 |
| Answer words, p95 | 49 | 52 | 49 |
| Answer words, max | 876 | 404 | 77 |
| Answers of 1-3 words | 972 | 129 | 130 |
| Answers over 150 words | 33 | 12 | 0 |
| Empty answers | 0 | 0 | 0 |
| Answers with no Bengali script | 79 | 4 | 4 |
| Answers with web residue (URL, "YouTube", trailing "...") | 138 | 12 | 37 |
| Questions with a time or price cue (keyword heuristic) | 938 | 133 | 247 |
| Questions naming a place (keyword heuristic) | 3,809 | 526 | 1,098 |

**Dev is not a perfect stand-in for dev-test.** Dev-test leans to India (59% against 49%), its answers are longer (median
31 words against 22) and it has no very long ones. Scores on the two must not be compared directly.

**Categories.** 18 topics, moderately imbalanced: from `general` (1,300 train rows) to `cloths` (375).

## Overlap with train

| | Dev | Dev-test |
|---|---|---|
| Question appears exactly in train (normalised) | 67 (3.6%) | 123 (3.4%) |
| Lexically near a train question | 577 (30.6%) | 1217 (33.2%) |
| No close train question | 1239 (65.8%) | 2327 (63.5%) |
| **Reference answer appears verbatim in train** | 286 (15.2%) | 742 (20.2%) |
| ... and is longer than 5 words | 248 | 689 |

"Near" means character 3-5-gram TF-IDF cosine of at least 0.8. *Hand-checked:* it is a lexical class, not a paraphrase class.
Pairs above 0.85 were mostly true paraphrases. Between 0.80 and 0.85 many are related but different questions ("when was
Chattogram founded" / "when was Chattogram *port* founded").

This overlap is in the official splits and using train is allowed, so it is not a rule violation. It does mean a system can gain
by recalling train answers. **All our results are therefore also reported on the "no close train question" slice.**
We do not know whether the newly written blind test overlaps with train in the same way.

## Label quality

- **Duplicates inside train:** 213 extra rows repeat a question. 160 repeated questions have different answers;
  209 questions occur in both regions. *Hand-checked:* some differences are regional (festivals listed for Bangladesh and for
  India), others are just two different snippets.
- **Wrong references exist.** *Hand-checked examples in dev:* "best player of the women's ODI **cricket** World Cup" is answered with
  footballer Aitana Bonmatí; "first woman to win the Nobel in economics" is answered with a list beginning "Jane Austen, Pearl S. Buck".
- **Off-target references exist.** Several answers are web snippets on the topic that do not answer the question asked.
- **Many answers read as machine-translated.** This is a style the metric rewards and a fluent model will not reproduce by itself.
- **Region is a property of where the query was issued**, not of the answer: 268 train rows tagged `in` name Bangladesh in the answer.

So BERTScore against these references measures agreement with a noisy snippet, not truth.

## Tokenisation and truncation

Measured on 2,000 train answers:

| Tokeniser | Tokens per Bangla word | Mean answer tokens | Answers over 256 tokens |
|---|---|---|---|
| TituLM-Llama-3.2-3B | 1.72 | 46 | 0.3% |
| Gemma 3 / Gemma 4 | 1.75 | 47 | 0.3% |
| Sarvam-1 | 2.05 | 55 | 0.4% |
| Qwen3.5 | 4.50 | 120 | 1.5% |
| **Qwen2.5 (starter script default)** | **7.12** | 191 | **30.3%** |

The starter LoRA script generates at most 256 tokens, so with its default Qwen2.5 model it would cut off answers as long as
30% of the references. mT5: 87 train answers (0.6%) exceed 256 tokens and 24 exceed 512.

## Splits used here

Train for fitting, dev for selection, dev-test only for the final frozen systems. No extra internal split was made: dev is
already separate and overlap is handled by reporting slices.
