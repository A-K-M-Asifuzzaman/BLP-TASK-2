# Kaggle accounts: who runs what, and GPU accounting

Kaggle accounts are personal. **Each person signs in to and launches runs from their own account only.**

- **Owner's account (alias `primary`).** The only account that scripts in this repository can use. Its login stays outside
  the repository, in `~/.kaggle/access_token`; nothing is committed or printed.
- **Collaborator's account (alias `secondary` in the ledger).** Operated only by the collaborator, in their own browser. No
  script, key or tool on the owner's machine acts for it: `scripts/kaggle_account.py` refuses every alias except `primary`.
  The notebook and model file are shared with them privately on Kaggle; they decide themselves whether to run them, and share
  the finished copy back. The owner reads it with the owner's own login (`scripts/p2d_remote.py`, `docs/phase2d/KAGGLE_RUNBOOK.md`).
- **Earlier versions** of these scripts could switch to a second account's key. That was removed on 2026-12-23. No BLP GPU
  run was ever launched that way: every entry in the ledger so far is on `primary`.
- **Launching on `primary`:** `push_kernel.py` requires `--account primary`, `--project BLP` and `--authorized-by
  "<approval>"`, checks the authenticated username, prints the remaining quota and appends the run to the ledger.
- **Ledger.** `experiments/gpu_ledger.jsonl` records every BLP GPU run with its project, account alias, approval and charged
  hours, including runs the collaborator launched. Other projects keep their own records.
- **Approval required.** No GPU job runs without an explicit approval for that experiment.
