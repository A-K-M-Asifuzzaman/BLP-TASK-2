# Licensing and data governance: proposals waiting for the owner

**Nothing here is in force (26 December 2026).** The repository deliberately has no root `LICENSE`, so by default nobody may reuse
the code. This is an engineering check, not legal advice.

## 1. Apache License 2.0 for the original code

`LICENSE` (unmodified text from apache.org) and `NOTICE` in this folder are ready to be copied to the root after approval.
**No blocker was found.** Apache-2.0 would cover the first row only and overrides none of the others.

| Group | What | Licence | Consequence |
|---|---|---|---|
| **Original source code** | `src/`, `scripts/`, `tests/`, `notebooks/`, CI, original documentation | Apache-2.0 proposed | a line comparison with the organisers' repository found only a few common argument-parser lines in `src/lm.py` |
| **Third-party dependencies** | PyTorch, Transformers, PEFT, Accelerate, scikit-learn, NumPy, NLTK, SacreBLEU, rouge-score, bert-score, regex, SentencePiece, protobuf, pytest | Apache-2.0, BSD, MIT and similar (installed package metadata) | not in the repository; compatible |
| | organisers' scorer, format checker and examples | **no licence stated for the code** | imported from a separate clone, not redistributed; do not copy them here |
| | `paper/acl_natbib.bst`, `paper/acl.sty` | LPPL (in the `.bst` header); none stated for the `.sty` | in the repository; excluded |
| **Non-commercial scoring packages** | csebuetnlp `normalizer`, BanglaBERT | **CC BY-NC-SA 4.0** | not in the repository. Running the official Bangla scoring is non-commercial only, whatever our code's licence |
| **Dataset** | MultiNativQA | CC BY-NC-SA 4.0 | splits not in the repository; see section 2 for an earlier exception |
| **Pretrained models, adapters** | TituLM-Llama-3.2-3B; our LoRA adapter (not published) | Llama 3.2 Community License; the adapter was also trained on CC BY-NC-SA data | excluded; publishing the adapter is a separate decision |
| | multilingual-E5-base, BGE-M3; mT5-base | MIT; Apache-2.0 | not in the repository |
| **Generated research artifacts** | scores, statistics, flags, retrieval indices | our own measurements | no dataset text; Apache-2.0 or CC BY 4.0 possible, owner's choice |
| | prediction files under `results/` | treat as CC BY-NC-SA 4.0 | 12% of System C's dev answers repeat a training answer word for word |

**Before approval: who must agree?** Copyright in the code belongs to whoever wrote it, or to their employer. That is a different
question from who becomes an author of the paper.
- **From the Git record:** all commits on all branches carry one identity, A K M Asifuzzaman. That does not show whether anyone
  else wrote code that was committed for them.
- **To confirm by the owner:** (1) nobody else contributed code; anyone who did must agree in writing. (2) East Delta University has no
  claim on code written for study or employment there. (3) Much of the code was written with an AI assistant (Claude); how far such
  code is protected by copyright differs between countries, and this does not prevent releasing it under Apache-2.0.
- An instructor or co-author who contributed only ideas or text to the paper does not normally hold copyright in the code.

## 2. The 60 dev items that were public

Resolved on 26 December 2026 with the owner's approval: the text was removed from the current files on this branch, and a separate
pull request does the same for `main`. What was public, how to rebuild it and the attribution are in
`results/dev/REVIEW_FILES.md`.
