#!/bin/zsh
# Phase 2C generation chain (Mac MPS, frozen I1b). Pre-registered in docs/phase2c/PREREGISTRATION.md (c8bac93).
cd "/Volumes/ssd(mac)2/BLP TASK 2/BLP-TASK-2"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8 TOKENIZERS_PARALLELISM=false
run() {  # label split style
  o=results/phase2c/dev/$1
  [ -f $o.items.jsonl ] && { echo "skip $1"; return; }
  echo "$(date +%T) start $1 $2 $3"
  .venv/bin/python scripts/local_generate.py --adapter checkpoints/m01_epoch1 --split $2 --style $3 --answer-no-repeat 4 --bs 16 --out $o.jsonl || return 1
  .venv/bin/python src/evaluate.py --gold data/dev.jsonl --pred $o.jsonl --out $o --flags data/flags_dev.json --device mps || return 1
  echo "$(date +%T) done $1"
}
for spec in "D rag2c/tfidf/dev rag4" "E rag2c/dense/dev rag2" "F rag2c/dense/dev rag4" "G rag2c/hybrid/dev rag2"; do
  run ${=spec} || { echo "FAILED $spec"; exit 1; }
done
echo ALL_DONE
