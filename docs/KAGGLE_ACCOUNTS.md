# Kaggle execution and GPU accounting

- **Execution account.** New runs use one authorized Kaggle account. Its username is kept outside this public repository,
  in a local settings file. `scripts/kaggle_account.py` checks the signed-in account before every call and stops on any
  other, or if that file is missing. There is no switching and no fallback.
- **Provenance.** Every GPU run up to 2026-12-22 used a different account from the current one. Rows in
  `experiments/gpu_ledger.jsonl` with account `primary` mean that earlier account. No script uses it any more. New rows say
  `execution-2026-12-23`.
- **Correction (2026-12-23).** Phase 2D documents described the execution account as a collaborator's (alias `secondary`).
  That description is withdrawn. No GPU run took place under it.
- **Before any GPU run,** all of these must hold (`check_start`): Kaggle's account-policy requirements are recorded as resolved
  (`POLICY_CLEARED`; resolved on 2026-12-26, see below), and the date is 26 December 2026 00:00 UTC or later. Passing the date alone is
  not enough.
- **What Kaggle's rule is (read 2026-12-26).** The [Terms of Use](https://www.kaggle.com/terms) (effective 22 June 2025) do not allow a
  person to have, control or operate more than one *active* account, and Kaggle may ban accounts for it. Kaggle staff have
  [confirmed](https://www.kaggle.com/discussions/general/192527) that this covers all use, not only competitions. So the guard enforces
  a real Kaggle rule; only the way it is implemented is ours. It is met once the owner has closed the earlier account (profile,
  Account tab, "Close Account"). A written answer from Kaggle support is not needed for that. **Resolved on 2026-12-26:** the
  owner stated that the earlier account is closed. The account's public page confirms it: it changed from normal to "not found" (HTTP 404)
  at 10:45 UTC and stayed so, while the current account's page loads. Kaggle has given no written clearance; the basis is its published
  terms.
- **Approval required.** No GPU job runs without an explicit approval for that experiment. `push_kernel.py` needs
  `--project BLP` and `--authorized-by "<approval>"`; the Phase 2D pilot needs `p2d_remote.py launch --go "<approval>"`.
- **Ledger.** `experiments/gpu_ledger.jsonl` records every BLP GPU run: project, account, approval, charged hours. Only one GPU
  session runs at a time, so that its charge can be measured.
- **Shared quota (2026-12-26).** The account's weekly quota is shared with the owner's RETECO project. Both plans are in one
  small file outside the repositories, next to the account settings (`gpu_allocation.json`: project, run, cap, state,
  charge; no credentials). Each project edits only its own rows. The BLP launch stops if the file is missing, if RETECO's run is
  marked as running, if any session of the account is active, or if fewer than 2 h would be left on top of RETECO's reserved
  hours. Order agreed with the RETECO session on 2026-12-26:
  BLP pilot (cap 1.7 GPU-h), then RETECO pilot (cap 3.5 GPU-h); if only one project is cleared, it may go first. Larger runs of
  either project need the owner's approval and a new entry.
- **Earlier outputs.** The downloaded outputs of the five Phase 2A and 2B kernels (adapters, predictions, logs) are kept outside git;
  `experiments/kaggle_artifacts.sha256` lists their checksums.
- **No credentials** are stored in the repository or printed by the scripts.
