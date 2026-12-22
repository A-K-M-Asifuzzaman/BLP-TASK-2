# Official rules, verified 2026-12-22

Sources read: the [task website](https://multilingual-qa.github.io/), the starter repo at commit
`de491fe8c00a0e41eaad208e9d39a6c39b483f6f` (4 Nov 2026), and the public API of the live competition
(`eval.qcri.org`, challenge 6, phase 8).

## Differences from our project brief

| Our brief | What the official sources say |
|---|---|
| Competition at `eval.ai/.../2738` | The README links **https://eval.qcri.org/web/challenges/challenge-page/6/overview**. It is live and holds the leaderboard. The `eval.ai/2738` page and API returned HTTP 503 on every attempt, so we could not tell what it is. |
| Run `python data/prepare_data.py` | The script is **not in the repo** (`.gitignore` excludes `data/*.py`). The JSONL files are shipped ready-made. Our `scripts/prepare_data.py` checks their hashes instead. |
| `pip install -r requirements.txt` is enough for the scorer | `bert-score` is **missing** from it, although `scorer/bertscore.py` imports it. We pin `bert-score==0.3.13`. |
| BERTScore, layer 9, BanglaBERT | Confirmed in code, website and competition page. |
| 500 blind questions | Confirmed on the website. |

The README also mentions Codabench once ("submit it through the Codabench page"). The submission-site section and the
live challenge both point to EvalAI at QCRI, so we treat the Codabench line as left over.

## Rules that bind this project

- **2A:** one separate model per language. The website says: "Each model only ever sees its own language."
  We therefore train on Bangla rows only. Pre-trained multilingual models are allowed.
- **Dev-test is off limits for training:** "The MultiNativQA test split is our dev-test set and must not be used for training."
- **External data:** any pre-trained model (open or closed) and any public data may be used if described in the paper.
  The submission form asks whether data beyond the MultiNativQA train/dev splits was used.
- **Dev may be trained on.** The form's wording treats train and dev as ordinary data. Phase 2A uses dev for selection only.
- **Ranking:** BERTScore F1 per track. ROUGE-1/2/L, METEOR, BLEU, BERTScore P/R are shown but not ranked.
- **Coverage:** a submitted track must answer every question of that language. Empty answers score 0.
- **File:** `task.jsonl` or a zip with exactly one `.jsonl`. Fields `id, subtask, lang, answer, model`, all strings.
  One model name per 2A language.
- **Limits (development phase):** 100 submissions a day, 300 a month. One account per team.
- **Paper:** only teams on the leaderboard in the evaluation phase can submit. Four pages of content plus references, ACL
  template, title `<Team Name> at BLP-2027 Task 2: <Descriptive title>`.
- **Data licence:** CC BY-NC-SA 4.0.

## Dates

| Date | Event |
|---|---|
| 15 Jan 2027, 11:59:59 UTC | Development phase closes (from the competition API) |
| 15 Jan 2027 | Blind test released, evaluation opens |
| 24 Jan 2027 | Registration ends |
| 31 Jan 2027 | Evaluation ends |
| 3 Feb 2027 | Rank list |
| 15 Feb 2027 | System paper due |
| 26 Mar 2027 | Notification |
| 16 Apr 2027 | Camera-ready |

## Metric as implemented

`bert_score` with `csebuetnlp/banglabert`, `num_layers=9`, no IDF, no baseline rescaling, 512-token truncation. Both sides are
passed through the csebuetnlp normaliser first. The official code does not pin the encoder revision. We used
`9ce791f330578f50da6bc52b54205166fb5d1c8c`, the current head.

**Regression check.** On 200 dev items (question submitted as the answer) F1 is 0.446109 on Mac CPU, on Mac GPU and on a Kaggle
T4 (with transformers 4.57 and 5.17 respectively). `tests/test_pipeline.py` freezes a 32-item version of this.

**Reference points on the same 200 items.** These show how compressed the scale is.

| "System" | BERTScore F1 | ROUGE-L |
|---|---|---|
| Fixed English sentence | 0.309 | 0.005 |
| A *random other* reference answer | 0.384 | 0.067 |
| The question copied back | 0.446 | 0.093 |
| The reference itself | 1.000 | 1.000 |

## Development leaderboard, 2A-bn, read 2026-12-22

Public scores on dev-test, for context only. They are other teams' claims and nothing here was tuned on them.
16 entries. Top: 0.5837, 0.5836, 0.5831, 0.5811. Median 0.562. Organisers' mT5: 0.5081 (the official README reports it as a dev-test result). **We have not submitted.**
