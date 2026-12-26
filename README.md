# BLP-2027 Task 2: Multilingual Cultural QA, track 2A-bn (Bangla, monolingual)

Research code for the Bangla monolingual track of [BLP-2027 Task 2](https://multilingual-qa.github.io/).
Ranking metric: BERTScore F1 (`csebuetnlp/banglabert`, layer 9), computed with the organisers' unmodified scorer.

## Setup

```bash
git clone https://github.com/AridHasan/blp27_task2 external/blp27_task2
git -C external/blp27_task2 checkout de491fe8c00a0e41eaad208e9d39a6c39b483f6f
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
.venv/bin/python scripts/prepare_data.py      # copies and SHA-256-verifies the Bangla splits
.venv/bin/python -m pytest -q tests
```

## Layout

| Path | What |
|---|---|
| `src/lm.py` | LoRA fine-tuning and generation |
| `src/evaluate.py` | official scorer plus per-region, per-topic and train-overlap slices |
| `scripts/` | data verification, audit, retrieval diagnostic, Kaggle push |
| `notebooks/kaggle/` | the exact scripts run on Kaggle GPUs |
| `experiments/registry.jsonl` | one line per run, including failures |
| `results/` | metrics and predictions |
| `docs/phase2a/` | audit, evaluation and findings |

Status: see `RESEARCH_EXECUTION_STATUS.md` on the working branch.

## Data and licence

MultiNativQA is CC BY-NC-SA 4.0. The splits are not included; `prepare_data.py` reads them from the official repository.
Some stored predictions repeat training answers, under the same licence (`results/dev/REVIEW_FILES.md`). The dev-test split is never used for training. Model weights are not committed.
