**Current summary: [`PROGRESS_2026-12-30.md`](PROGRESS_2026-12-30.md).** The text below is the Phase 2A record of 22 December and is
out of date.

# Instructor handoff: Phase 2A (BLP-2027 Task 2, 2A-bn)

Read these in order:

1. `RESEARCH_EXECUTION_STATUS.md`: state, final numbers, blockers.
2. `docs/phase2a/EVALUATION.md`: all scores, with significance tests.
3. `docs/phase2a/SCIENTIFIC_FINDINGS.md`: what is a finding, what is engineering, what is only a hypothesis.
4. `docs/phase2a/PHASE2B_RECOMMENDATION.md`: the one proposed next experiment.

Points that need your judgement:

- The final system (dev-test 0.4948) is only slightly above our partial mT5 baseline (0.4903). It is clearly below a
  copy-the-nearest-train-answer control (0.5232).
- The factuality sample was labelled by Claude, not by a person.
- Nothing was submitted to EvalAI.
- Phase 2A used all 3 approved GPU-hours. Phase 2B needs about 1.5-2 more.
