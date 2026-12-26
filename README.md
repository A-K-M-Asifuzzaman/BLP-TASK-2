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
| `notebooks/kaggle/` | the exact scripts run on Kaggle GPUs, and the Phase 2D notebooks |
| `experiments/registry.jsonl` | one line per run, including failures |
| `results/` | metrics and predictions |
| `docs/phase2a/` ... `docs/phase2d/` | audit, pre-registrations, results and conclusions per phase |
| `paper/` | paper draft; its tables are generated from `results/` |

## Results

Official metric, computed locally with the organisers' scorer. **No leaderboard submission has been made, and no human has
verified the factual correctness of the answers.**

| System | Dev F1 | Dev-test F1 |
|---|---|---|
| Copy the nearest train answer (control) | 0.5209 | 0.5232 |
| TituLM-3B + LoRA, answer-only 4-gram ban | 0.5126 | 0.4948 |
| **+ 2 retrieved train QA pairs (final system)** | **0.5441** | **0.5271** |

- Final system, prediction pipeline and submission steps: `docs/FINAL_SYSTEM.md`
- What did not work: `docs/NEGATIVE_RESULTS.md`
- Status and open items: `RESEARCH_EXECUTION_STATUS.md`
- Paper draft: `paper/main.tex` (`python scripts/paper_tables.py && tectonic paper/main.tex`)

## Reproduce

| What | Where | Command |
|---|---|---|
| Splits, overlap flags, retrieval contexts | CPU | `python scripts/prepare_data.py && python scripts/audit_data.py && python scripts/build_rag.py` |
| Tests | CPU | `python -m pytest -q tests`; Kaggle script: `python tests/smoke_p2d.py pilot` and `... predict` |
| Decoding study (Phase 2D) and predictions | Kaggle T4 x2 | `docs/phase2d/KAGGLE_RUNBOOK.md` |
| Significance tests | CPU | `scripts/p2b_report.py`, `scripts/p2c_report.py`, `scripts/p2d_report.py` |

## Data and licence

MultiNativQA is CC BY-NC-SA 4.0. The splits are not included; `prepare_data.py` reads them from the official repository.
Exceptions: two review files hold 60 dev questions with references, and some predictions repeat training answers
(`docs/licensing/README.md`). The code has no licence yet; Apache-2.0 is proposed. The dev-test split is never used for training. Model weights are not committed.
