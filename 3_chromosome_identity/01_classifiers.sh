#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
T="$(clf_task "${TASK:?pass the task index as the first argument [1-$(clf_count)]}")"
[ -n "${T}" ] || { echo "01_classifiers: index ${TASK} out of range [1-$(clf_count)]" >&2; exit 2; }
M="${T%%:*}"; RUN="${T##*:}"
require "${G}/refwin22_composition.npz"
case "${RUN}" in
  rf_cm)   FLAGS=(--confusion) ;;
  xgb_cm)  FLAGS=(--clf xgb --confusion) ;;
  lr_cm)   FLAGS=(--clf lr --confusion --families)
           require "${G}/refwin22_repeat_families.npz" ;;
  rf_fam)  FLAGS=(--clf rf --families --arms kmer4_plus_fam)
           require "${G}/refwin22_repeat_families.npz" ;;
  xgb_fam) FLAGS=(--clf xgb --families --arms kmer4_plus_fam)
           require "${G}/refwin22_repeat_families.npz" ;;
  lr_inc)  FLAGS=(--clf lr --families --incremental --arms emb_plus_comp emb_resid_comp)
           require "${G}/refwin22_repeat_families.npz" ;;
  rf_inc)  FLAGS=(--clf rf --families --incremental --arms emb_resid_comp)
           require "${G}/refwin22_repeat_families.npz" ;;
  xgb_inc) FLAGS=(--clf xgb --families --incremental --arms emb_resid_comp)
           require "${G}/refwin22_repeat_families.npz" ;;
  *) echo "01_classifiers: unknown run '${RUN}'" >&2; exit 2 ;;
esac
banner "01_classifiers chromosome resolution | ${M} | ${RUN}"
py_cpu "${PIPE}/refwin22_chrom_resolution.py" --model "${M}" ${FLAGS[@]+"${FLAGS[@]}"}
banner DONE
