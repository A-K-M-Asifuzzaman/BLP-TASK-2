# Pilot run: start here

Thank you for lending GPU time. You run one notebook from **your own** Kaggle account. Nobody needs your password or API
key, and the notebook never asks for one.

**What it costs:** about 0.7-1.0 GPU-hours of your weekly quota (20-30 minutes on T4 x2, charged double). It stops
generating by itself 30 minutes after it starts, so the whole session should stay under about 50 minutes (1.7 GPU-hours).
It trains nothing and uploads nothing.

## Files in this package

| File | Use |
|---|---|
| `m01_epoch1.zip` | the model adapter: upload it as a private dataset (step 1) |
| `p2d_collaborator.ipynb` | the notebook to run (step 2) |
| `RUN_REPORT.txt` | fill in and send back |
| `SHA256SUMS` | checksums, if you want to verify the files: `shasum -a 256 -c SHA256SUMS` |

## Steps

1. **Upload the adapter.** kaggle.com -> **Create -> New Dataset** -> drop in `m01_epoch1.zip` -> title `blp-m01-epoch1`
   -> keep it **Private** -> **Create**. Kaggle unpacks the zip. The dataset must then show a folder with these files (an
   extra folder level does not matter):
   ```
   m01_epoch1/adapter_model.safetensors     (97 MB)
   m01_epoch1/adapter_config.json
   m01_epoch1/README.md, NOTICE.txt, LLAMA_3.2_COMMUNITY_LICENSE.txt
   ```
   Please keep it private: the model's licence terms have not been cleared for publishing.
2. **Import the notebook.** **Create -> New Notebook -> File -> Import Notebook** -> `p2d_collaborator.ipynb`.
3. **Settings, right-hand panel.**
   - Accelerator: **GPU T4 x2** (not P100)
   - Internet: **On** (needs a phone-verified account)
   - **Add Input** -> your dataset `blp-m01-epoch1`
4. **Check your GPU quota.** You need **at least 2 hours** left. Write the number in `RUN_REPORT.txt`. If you have less,
   stop here and tell the study owner.
5. **Leave the code as it is.** The first code cell must say `MODE = "pilot"`.
6. **Start it:** **Save Version -> Save & Run All (Commit) -> Save**. You can close the browser. Do not also run the
   cells in the editor, and if the editor shows a running session, stop it: it uses your quota too.
7. **When it has finished** (open the notebook, then the finished version):
   - **Output** tab: download `p2d_pilot.zip`
   - **Logs** tab: download the full log
   - write your remaining GPU quota in `RUN_REPORT.txt` again
8. **Send back** `p2d_pilot.zip`, the log and `RUN_REPORT.txt`.

**If it fails,** send the log and stop. Please do not retry, change settings or start the full run; the owner will tell you
what is next. "No adapter_model.safetensors with the expected SHA-256" means the dataset was not added as an input.
