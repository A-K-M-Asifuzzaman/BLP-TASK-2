# Kaggle accounts: isolation and GPU accounting

- **Credentials live outside the repository.** They are in `~/.config/kaggle-accounts/` (directory 0700, files 0600):
  `accounts.json` maps each alias to its username, and `<alias>/kaggle.json` holds that account's API key. The primary
  account keeps its CLI login in `~/.kaggle/access_token`. Nothing here is committed or printed.
- **Isolation.** The Kaggle CLI always tries `~/.kaggle/access_token` first. Any non-primary account therefore runs with
  `HOME` and `KAGGLE_CONFIG_DIR` set to its own directory, so the primary's token is invisible to it
  (`scripts/kaggle_account.py`). Inherited `KAGGLE_*` variables are stripped. Output lines that mention keys or tokens
  are dropped.
- **No implicit account.** `push_kernel.py` requires `--account`, `--project BLP` and `--authorized-by "<approval>"`.
  Before pushing, it checks that the authenticated username matches the registry, prints the remaining quota and appends
  the run to `experiments/gpu_ledger.jsonl`. `kernel_log.py` also requires `--account`.
- **Read-only check:** `python scripts/kaggle_account.py check <alias>` prints the username, authentication status and
  GPU quota.
- **Ledger.** `experiments/gpu_ledger.jsonl` records every BLP GPU run with its project, account alias, approval and
  charged hours. Other projects that share an account track their own usage in their own repositories, so a quota change
  on a shared account is not attributed to BLP without a matching ledger entry.
- **Approval required.** No GPU job runs without an explicit approval for that experiment. Phase 2C is approved for
  0 GPU-hours.
