# Phase 2D pilot: result

Run on 2026-12-26, 13:15-13:25 UTC, on Kaggle T4 x2. Criteria: `PILOT_GO_NO_GO.md`, fixed on 2026-12-23 before any output existed.

**Verdict: GO** (all six checks pass). This says that the full run is feasible and that the set-up is the registered one. It
says nothing about which decoding is better. No pilot score was opened for this report, and none may influence the full run.
**The full run has not started and needs the owner's separate approval.**

| # | Check | Required | Measured | Pass |
|---|---|---|---|---|
| 1 | Revisions | code, adapter, model, settings and 160 ids as registered | all identical (code `4ec1362`) | yes |
| 2 | Completeness | 5 conditions and E0 on 160 questions, no budget stop | 6 x 160 answers, none empty, none stopped | yes |
| 3 | Baseline integrity | at least 90% of C0 answers identical to System C | 158 of 160 = 98.75% (95% Wilson interval 95.6-99.7%) | yes |
| 4 | Memory | peak allocated + 1.4 GB at most 13.5 GB per T4 | 9.1 + 1.4 = 10.5 GB | yes |
| 5 | Runtime | projected end of generation at most 7,650 s | 4,992 s | yes |
| 6 | Quota | projected charge at most 6 GPU-h, and that much left | 3.17 GPU-h; 44.83 h left | yes |

## Cost

- Script 584 s, session 586 s. It waited in Kaggle's queue for about 2 h 25 min, which costs nothing.
- **Charge: 0.17 GPU-h** (quota read before and after, rounded to 0.01 h), against an estimate of 0.7-1.0 and a cap of 1.7.
- That is about 1x the wall time. Earlier T4 x2 runs were charged about 2x, and the projection above assumes 2x. If 1x also holds for
  the full run, it would cost about 1.6 GPU-h. One short run does not establish this, so 3.17 stays the planning figure.
- Full run, projected: 95 min in total. Slowest condition: B4L2, 33 min.

## Observations (registered as "reported, not a reason to stop")

| | C0 | M24 | M46 | B4 | B4L2 |
|---|---|---|---|---|---|
| Median answer length, tokens | 15 | 30 | 43 | 22.5 | 37 |
| Answers below the set minimum after clean-up | - | 43 (26.9%) | 87 (54.4%) | - | - |
| Cut off at the length limit | 1.3% | 1.9% | 2.5% | 0.6% | 1.9% |
| Repetitive | 1.3% | 1.9% | 1.3% | 1.9% | 3.8% |

**Many M24 and M46 answers are still short.** The likely reason: when the model may not stop yet, it often starts a new
"question:" line, and the frozen clean-up step removes everything from that line on. The raw text before clean-up is not saved, so
this is inferred from the code and from these counts: 30 of the 43 short M24 answers and 40 of the 87 short M46 answers are
identical to C0. The minimum does work elsewhere: the median length rises from 15 to 30 and 43 tokens.

**Consequence for the full run:** M24 and M46 test "minimum length plus the frozen clean-up", not a guaranteed length, so a null result
would not show that longer answers do not help. The protocol is not changed; the paper must state this.

## Failures and deviations

- No crash, no out-of-memory error, no retry; one session only.
- Two C0 answers differ from the Mac output of System C; differences between devices were expected.
- Runtime and charge come from a single run, so their variation is unknown.

## Files

`results/phase2d/kaggle/p2d_pilot/`: answers, token counts, run metadata, `pilot_check.json`, and checksums of the raw download.
Kept out of the repository: the pilot's score files, so that they cannot influence the full run, and `E0.jsonl`, because it contains
the development questions.
