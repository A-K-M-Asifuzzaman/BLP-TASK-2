# Draft release notes: v1.0 (not released)

**To be published by the owner after the open items below are closed.** No tag or GitHub release has been created.

BLP-2027 Task 2, track 2A-bn (Bangla monolingual cultural QA): code, configurations, pre-registrations, per-question
scores and negative results.

- **Final system:** TituLM-3B + LoRA with two TF-IDF-retrieved training examples (`docs/FINAL_SYSTEM.md`). Local scores:
  dev 0.5441, dev-test 0.5271. No official result.
- **Findings:** retrieval helps when the examples are relevant; stronger dense retrieval gains mostly on questions with a
  near-equivalent training answer; retrieval-aware training added nothing (`docs/NEGATIVE_RESULTS.md`).
- **Not verified:** factual correctness. No human evaluation was performed.
- **Not included:** the dataset splits (CC BY-NC-SA 4.0, from the official repository) and model weights. Two review files do
  contain 60 dev questions with references (`docs/licensing/README.md`).

## Open before release

- [ ] Phase 2D run and decision (or an explicit decision to skip it)
- [ ] Blind-test submission and official score
- [ ] Pull requests: Phases 2A-2C and the human-review preparation reached `main` through PR #4 on 2026-12-22, so PRs #2 and #3
      are still open but add nothing to `main`. PR #5 (Phase 2D preparation) is open.
- [ ] **Licence for the code.** Apache-2.0 is prepared and no blocker was found (`docs/licensing/README.md`); it is not in
      force until the owner approves it. Also decide whether the two review files stay.
- [ ] Whether to publish the adapter. It derives from a Llama 3.2 model (Llama 3.2 Community Licence) and was trained on
      CC BY-NC-SA data, so both sets of terms apply.
- [ ] Paper for review: build with `\anonymoustrue` in `paper/main.tex`; BLP 2027 reviews double-blind under the ARR anonymity
      rules. Ask the organisers whether the team name stays in the title during review
- [ ] Paper: final confirmation of the team name (proposed: EDU-NLP), author order, any additional authors and the contact
      address; Phase 2D and blind-test results
