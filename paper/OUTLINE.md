> **Superseded** by `main.tex` (the current draft). Kept as a record of the Phase 2A plan.

# <Team Name> at BLP-2027 Task 2: <title to be fixed after Phase 2B>

Working title: *What BERTScore Rewards in Bangla Cultural QA: A Bangla-Pretrained LLM, Train-Overlap Slices and a Retrieval Control*

ACL template, at most 4 pages plus references. Track: 2A-bn. Status markers: [done] written from measured results, [todo] needs results.

1. **Introduction** [todo]. Task: open-ended Bangla answers about Bangladesh and West Bengal. Contributions, kept strictly to what
   we measure:
   - (a) a LoRA-tuned Bangla-pretrained 3B LLM for 2A-bn, with its dev and dev-test scores;
   - (b) an audit showing 34-37% of dev/dev-test questions are exact or lexically near train questions and 15-20% of references
     occur verbatim in train, with scores broken down by that overlap;
   - (c) a retrieval control (copy the nearest train answer) that a fine-tuned model must beat to show it does more than recall;
   - (d) diagnostics beyond BERTScore: number agreement and a manually labelled sample.
2. **Task and data** [done in docs/phase2a/DATA_AUDIT.md]: splits, regions, label noise, the compressed metric range (a random
   other answer scores 0.384).
3. **System** [done in MODEL_SELECTION.md]: why a Bangla-pretrained base model (tokens per word, zero-shot NLL), the prompt,
   answer-only loss, LoRA set-up, T4 precision choices.
4. **Experimental set-up** [done]: train only for fitting, dev for selection, dev-test once per frozen system; the official scorer
   with a pinned encoder revision; the mT5 baseline (organisers' figure plus our budget-limited partial run).
5. **Results** [todo]: main table on dev and dev-test; slices by overlap, region and topic; the one Phase 2A ablation.
6. **Analysis** [todo]: failure types, number agreement, manual sample, and BERTScore against correctness.
7. **Limitations and ethics** [todo]: noisy machine-translated references; the metric does not measure factuality; temporal answers;
   whether results transfer to the blind test is unknown; licence of data and models.

## References to cite (verified to exist; check each bibliographic detail again before submission)

- Hasan et al. 2025. NativQA: Multilingual Culturally-Aligned Natural Query for LLMs. Findings of ACL 2025. https://aclanthology.org/2025.findings-acl.770/
- Alam et al. 2025. NativQA Framework. arXiv:2504.05995.
- Nahin et al. 2025. TituLLMs: A Family of Bangla LLMs with Comprehensive Benchmarking. Findings of ACL 2025. https://aclanthology.org/2025.findings-acl.1279
- Zhang et al. 2020. BERTScore: Evaluating Text Generation with BERT. ICLR 2020.
- Bhattacharjee et al. 2022. BanglaBERT. Findings of NAACL 2022. (encoder of the official metric)
- Xue et al. 2021. mT5. NAACL 2021. (official baseline)
- Hu et al. 2022. LoRA. ICLR 2022.
- Lewis, Stenetorp and Riedel 2021. Question and Answer Test-Train Overlap in Open-Domain QA Datasets. EACL 2021. https://aclanthology.org/2021.eacl-main.86
- Kovacs, Deutsch and Freitag 2024. Mitigating Metric Bias in Minimum Bayes Risk Decoding. arXiv:2411.03524. (only if MBR is used)
- Related Bangla cultural benchmarks, for context: BLUCK (arXiv:2505.21092); "From Facts to Folklore" BLanCK (IJCNLP-AACL 2025, 2025.ijcnlp-short.16).
