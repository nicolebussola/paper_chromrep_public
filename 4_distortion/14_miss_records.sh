#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
CONFIGS=(zeroshot zeroshot_last caduceus ntv3); KINDS=(shift truncation shuffle scatter)
k=$(( ${TASK:?pass the task index as the first argument [1-16]} - 1 ))
C="${CONFIGS[$(( k / 4 ))]}"; K="${KINDS[$(( k % 4 ))]}"
probe_args "${C}"
R="${G}/miss_records"; mkdir -p "${R}"
O="${R}/probe_${REC_NAME}_${K}"
COMMON=(--per-chrom 100 --n-control 100)
banner "14_miss_records records | ${C} | ${K}"
case "${K}" in
  shift)      py_gpu "${CR_REPO}/2_distorted_queries/shift_pair_probe.py" "${COMMON[@]}" --shifts 4096,16384,65536 "${PROBE_ARGS[@]}" --records "${O}.npz" --out "${O}.json" ;;
  truncation) py_gpu "${CR_REPO}/2_distorted_queries/truncation_pair_probe.py" "${COMMON[@]}" "${PROBE_ARGS[@]}" --records "${O}.npz" --out "${O}.json" ;;
  shuffle)    py_gpu "${CR_REPO}/2_distorted_queries/shuffle_pair_probe.py" "${COMMON[@]}" "${PROBE_ARGS[@]}" --records "${O}.npz" --out "${O}.json" ;;
  scatter)    py_gpu "${CR_REPO}/2_distorted_queries/shuffle_pair_probe.py" "${COMMON[@]}" "${PROBE_ARGS[@]}" --arms scatter --records "${O}.npz" --out "${O}.json" ;;
esac
banner DONE
