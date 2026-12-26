# Licence for the original code: proposal, not yet in force

**Status on 2026-12-26: prepared, waiting for the owner's final approval.** Until the owner approves it, no licence is
granted: the repository deliberately has no `LICENSE` file at its root, and by default nobody may reuse the code.
This is an engineering check, not legal advice.

**Proposal:** Apache License 2.0 (`APACHE-2.0.txt`, the unmodified text from apache.org) for the original code and
documentation only, with the notice below.

## Does anything prevent it?

No blocker was found. What was checked:

| Component | Licence | In this repository? | Consequence |
|---|---|---|---|
| PyTorch, Transformers, PEFT, Accelerate, scikit-learn, NumPy, NLTK, SacreBLEU, rouge-score, bert-score, regex, SentencePiece, protobuf, pytest | Apache-2.0, BSD, MIT and similar permissive licences (installed package metadata) | no, installed by the user | compatible |
| csebuetnlp `normalizer` | **CC BY-NC-SA 4.0, non-commercial research only** | no, installed by the user; the official scorer needs it | our code can still be Apache-2.0, but running the official Bangla scoring is limited to non-commercial research |
| Organisers' repository (scorer, format checker, example scripts) | **no licence stated** for the code; data CC BY-NC-SA 4.0 | no, cloned separately and imported | not redistributed. A line-by-line comparison found only a few common argument-parser lines in `src/lm.py` that also occur in their LoRA example |
| `paper/acl.sty`, `paper/acl_natbib.bst` | ACL style files; the GitHub repository states no licence, the `.bst` header carries its own terms | **yes** | excluded from our licence; own terms apply |
| `docs/phase2d/licences/LLAMA_3.2_COMMUNITY_LICENSE.txt` | Meta's text | **yes** | excluded |

## Not covered by the proposed licence

| Asset | Terms |
|---|---|
| MultiNativQA data | CC BY-NC-SA 4.0 |
| `results/dev/m01.review.csv`, `results/dev/m01.review_claude_labels.csv` | **contain 60 dev questions with their reference answers**, so CC BY-NC-SA 4.0 with attribution to MultiNativQA |
| Prediction files under `results/` | model output, but some answers repeat training answers word for word (12% of System C's dev answers), so treat them as CC BY-NC-SA 4.0 too |
| TituLM-Llama-3.2-3B and our LoRA adapter (not published) | Llama 3.2 Community License; the adapter was also trained on CC BY-NC-SA data |
| BanglaBERT (metric encoder, not included) | CC BY-NC-SA 4.0 |
| multilingual-E5-base, BGE-M3 (not included) | MIT |
| mT5-base (not included) | Apache-2.0 |

**Correction:** earlier documents said that no dataset text is redistributed. The two review files above have been public
since Phase 2A. The data licence allows non-commercial sharing with attribution under the same licence, so the
statement was wrong but the files need not be removed for that reason. Keeping or removing them is the owner's decision.

## Proposed `NOTICE`

```
BLP-TASK-2: Bangla cultural question answering for BLP-2027 Task 2
Copyright 2026 A K M Asifuzzaman

The Apache License 2.0 covers the original source code and documentation only. It does not cover the dataset,
text derived from it (including results/dev/*.review*.csv and prediction files), pretrained models, adapters,
the ACL style files or third-party licence texts. See docs/licensing/README.md.
```

## When the owner approves

1. Copy `APACHE-2.0.txt` to `/LICENSE` and the notice to `/NOTICE`.
2. Change the status line above and tick the item in `docs/RELEASE_NOTES_DRAFT.md`.
3. Confirm first that every copyright holder agrees, if there are other authors.
