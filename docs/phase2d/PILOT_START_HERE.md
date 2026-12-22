# Pilot run: start here

Thank you for lending GPU time. You will upload one file to Kaggle, run one ready-made notebook from **your own** account,
and send three files back. You need no knowledge of the project and you do not write any code.

- **Your time:** about 15 minutes of clicking, then a wait while it runs by itself.
- **GPU cost:** about 0.7-1.0 hours of your weekly quota. At most about 1.7 hours: the notebook stops generating by itself
  30 minutes after it starts, and Kaggle charges this GPU type at about double the clock time.
- **Privacy:** sign in to Kaggle in your browser as usual. Nobody needs your password or an API key, and the notebook never
  asks for one. It trains nothing and uploads nothing.

Kaggle sometimes renames or moves its buttons. If a name differs slightly, look for the closest match.

## Before you start

1. **Unzip `phase2d_pilot.zip`** (double-click it). You get a folder with five files:

   | File | Use |
   |---|---|
   | `START_HERE.md` | these instructions |
   | `m01_epoch1.zip` | the model file for step 1. **Do not unzip this one** |
   | `p2d_collaborator.ipynb` | the notebook for step 2 |
   | `RUN_REPORT.txt` | a short form to fill in; open it in any text editor |
   | `SHA256SUMS` | checksums. Optional: in a terminal in this folder, `shasum -a 256 -c SHA256SUMS` should say OK four times |

2. **If one of your Kaggle API keys was ever sent to someone or uploaded anywhere, cancel it now.** On kaggle.com, click
   your profile picture -> **Settings** -> the **API** section, and expire or delete the key. This run needs no key, so
   cancelling all of them is fine. Write "done" and the date in `RUN_REPORT.txt`, never the key itself.
3. **Check that your account is phone-verified** (same Settings page). Kaggle requires it for GPU and internet access.

## Run it

1. **Upload the model file.** Kaggle home page -> **Create** -> **New Dataset** -> drop in `m01_epoch1.zip`.
   - Title: `blp-m01-epoch1`
   - Visibility: **Private**. Please keep it private: the licences of the model and its training data have not been cleared
     for publishing.
   - Click **Create** and wait until Kaggle has finished processing. It unpacks the zip itself. You should then see these
     files (an extra folder level does not matter):
     ```
     m01_epoch1/adapter_model.safetensors     (about 97 MB)
     m01_epoch1/adapter_config.json
     m01_epoch1/README.md, NOTICE.txt, LLAMA_3.2_COMMUNITY_LICENSE.txt
     ```
2. **Import the notebook.** **Create** -> **New Notebook** -> menu **File** -> **Import Notebook** -> choose
   `p2d_collaborator.ipynb`. Leave the notebook private too.
3. **Set three things in the right-hand panel** (open it with the small arrow if it is hidden):
   - **Accelerator: GPU T4 x2.** Not P100 and not a single T4.
   - **Internet: On.**
   - **Add Input** -> your own datasets ("Your Work") -> `blp-m01-epoch1` -> **+**. It then appears under *Input*.
4. **Read your remaining GPU quota.** It is shown in the same panel, or under your profile's Settings/Quotas. You need **at
   least 2 hours**. Write the number in `RUN_REPORT.txt`. If you have less, stop here and tell the study owner.
5. **Check, but do not change, the code.** The first code cell must say `MODE = "pilot"`.
6. **Start it.** **Save Version** (top right) -> **Save & Run All (Commit)** -> **Save**. Write the start time in
   `RUN_REPORT.txt`.
   - It now runs on Kaggle's side. You can close the browser and switch off your computer.
   - Do not also press the "run" buttons in the editor. If the editor shows a running session, switch it off (power icon):
     it uses up your quota as well.

## When it has finished (usually after 20-30 minutes)

1. Open the notebook -> click the version number next to **Save Version** -> open the finished version. It should say
   *Successful*.
2. **Output** tab: download `p2d_pilot.zip`. You can ignore the other files.
3. **Logs** tab: use the **download** button to save the complete log. If there is no such button, copy the whole log into a
   text file.
4. Read your GPU quota again and fill in the rest of `RUN_REPORT.txt`. The new number can take a few minutes to appear.
5. **Send the study owner three files:** `p2d_pilot.zip`, the log and `RUN_REPORT.txt`. Please send them privately, and do
   not comment on any scores you see in the log: the owner checks this run without looking at them.

## If something goes wrong

**Please do not retry, change a setting or set `MODE` to "full".** A second run costs you quota again. Send the log and
`RUN_REPORT.txt`; the owner will tell you what is next.

| You see | It means |
|---|---|
| `No adapter_model.safetensors with the expected SHA-256` | the dataset was not added under *Input*, or its upload was incomplete |
| `Could not resolve host` or a failed `git clone` | Internet is off |
| only one GPU, or a P100, near the top of the log | the wrong accelerator was selected |
| still running after 60 minutes | cancel it (open the running version -> **Cancel**) and send the log |
