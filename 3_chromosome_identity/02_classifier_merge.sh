#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
for m in ${FAM_MODELS}; do
  for c in ${FAM_CLFS}; do
    banner "02_classifier_merge merge parts | ${m} | ${c}"
    py_cpu "${PIPE}/merge_refwin22_parts.py" --model "${m}" --clf "${c}"
  done
done
for m in ${CLF_MODELS}; do
  for c in lr rf xgb; do  # lr: lr_inc; rf, xgb: rf_inc / xgb_inc (zeroshot's families part is folded in again, harmlessly)
    banner "02_classifier_merge incremental arms | ${m} | ${c}"
    py_cpu "${PIPE}/merge_refwin22_parts.py" --model "${m}" --clf "${c}"
  done
done
banner "02_classifier_merge does the embedding add to composition?"
py_cpu "${PIPE}/chrom_incremental.py" | tee "${G}/stdout/chrom_incremental${CR_SUFFIX:-}.txt"
banner "02_classifier_merge confusion GC locality (LR)"
py_cpu "${PIPE}/confusion_gc_locality.py" --clf lr | tee "${G}/stdout/confusion_gc_locality_lr${CR_SUFFIX:-}.txt"
banner DONE
