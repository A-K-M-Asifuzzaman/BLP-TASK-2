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
| **Dataset** | MultiNativQA | CC BY-NC-SA 4.0 | splits not in the repository; see section 2 for the exception |
| **Pretrained models, adapters** | TituLM-Llama-3.2-3B; our LoRA adapter (not published) | Llama 3.2 Community License; the adapter was also trained on CC BY-NC-SA data | excluded; publishing the adapter is a separate decision |
| | multilingual-E5-base, BGE-M3; mT5-base | MIT; Apache-2.0 | not in the repository |
| **Generated research artifacts** | scores, statistics, flags, retrieval indices | our own measurements | no dataset text; Apache-2.0 or CC BY 4.0 possible, owner's choice |
| | prediction files under `results/` | treat as CC BY-NC-SA 4.0 | 12% of System C's dev answers repeat a training answer word for word |

**Before approval:** if other people wrote code, each must agree. Authorship is still open.

## 2. Public review files with 60 dev questions and references

**What is public.** `results/dev/m01.review.csv` and `results/dev/m01.review_claude_labels.csv`: the same 60 dev items, each with
question, reference answer and model answer. Both were committed on 22 December 2026 and are on `main`, on all five
research branches and in the history. Earlier documents wrongly said that no dataset text was redistributed.

**How far it may have spread.** GitHub shows 0 forks and, for the last 14 days, 252 clones from 98 sources and 6 page views. Our own CI
and Kaggle runs also clone, so outside copies can be neither confirmed nor ruled out.

**Rules checked.** The dataset licence allows non-commercial sharing with attribution under the same licence; the files carried no
attribution. The official README and task website set no further limit on republishing dev data. They do forbid training on the
MultiNativQA test split (our dev-test) and say the blind test will have the same licence. The dev data are already public from
the organisers. So this looks like unnecessary redistribution without attribution, not a leak of hidden data.

**Proposal (not carried out):**

| File | Change | Reproducibility, already verified |
|---|---|---|
| `m01.review.csv` | remove from the current tree | `python src/analyze.py --gold data/dev.jsonl --pred results/dev/m01.jsonl --out <dir>/m01 --review 60` rebuilds it byte for byte (SHA-256 `e70d1158579062cc61799d93d824a4b3b04753901ba81b49669bd9beee4a1550`) |
| `m01.review_claude_labels.csv` | keep `id`, `region`, `category`, label and error type; drop question, reference and answer | joining by `id` with the file above rebuilds the original byte for byte (SHA-256 `12bf01cbf6d1724739993e318a0da074c8826632cb99f32436fa4896ce5d9398`) |

- Apply the same change on `main` through a small separate pull request; removing the files on the research branch alone leaves them public.
- Update the pointer in `docs/phase2a/ERROR_ANALYSIS.md` and add both names to `.gitignore`.
- Private verified copies exist in two places, so nothing is lost.
- **History stays as it is.** The text remains reachable in old commits. Rewriting history would break the pinned commits that Phase 2D
  and the paper depend on, and could not recall existing copies.
- Prediction files stay: they are needed to check the scores, and the licence allows them with the attribution given here.

**Attribution:** MultiNativQA, Hasan et al. (2025), https://huggingface.co/datasets/QCRI/MultiNativQA, CC BY-NC-SA 4.0.
