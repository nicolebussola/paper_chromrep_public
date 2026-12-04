#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
T="$(probe_task "${TASK:?pass the task index as the first argument [1-$(probe_count)]}")"
[ -n "${T}" ] || { echo "01_probes: index ${TASK} out of range [1-$(probe_count)]" >&2; exit 2; }
IFS=: read -r A B C D <<< "${T}"
COMMON=(--per-chrom 100 --n-control 100)
PAT=(--n-patients 5 --patient-seed 11)
mkdir -p "${G}/chord_records"
case "${A}" in
  shiftrec)      # A=shiftrec B=config
    probe_args "${B}"
    banner "01_probes shift 4,096 records | ${B}"
    py_gpu "${PIPE}/shift_pair_probe.py" "${COMMON[@]}" --shifts 4096 "${PROBE_ARGS[@]}" \
        --records "${G}/shift_records_3pct_${REC_NAME}.npz" --out "${G}/shift_records_3pct_${REC_NAME}.json" ;;
  chord)         # A=chord B=config C:D = --only condition, e.g. suffix:126976
    probe_args "${B}"
    banner "01_probes chord records | ${B} | ${C}:${D}"
    py_gpu "${PIPE}/truncation_pair_probe.py" "${COMMON[@]}" "${PROBE_ARGS[@]}" --only "${C}:${D}" \
        --out "${G}/chord_records/truncation_${REC_NAME}.json" \
        --records "${G}/chord_records/truncation_${REC_NAME}.npz" ;;
  *)             # A=config B=probe C=arm
    probe_args "${A}"
    case "${B}" in
      shift|truncation|shuffle)
        if [ "${C}" = patient ]; then ARM=("${PAT[@]}"); OS=_patient; else ARM=(); OS=""; fi
        banner "01_probes ${B} | ${A} | ${C} arm"
        py_gpu "${PIPE}/${B}_pair_probe.py" "${COMMON[@]}" "${PROBE_ARGS[@]}" ${ARM[@]+"${ARM[@]}"} \
            --out "${G}/${B}_pair_probe${PROBE_SUF}${OS}.json" ;;
      scatter)
        banner "01_probes scattered shuffle | ${A} | reference arm"
        py_gpu "${PIPE}/shuffle_pair_probe.py" "${COMMON[@]}" "${PROBE_ARGS[@]}" --arms scatter \
            --out "${G}/shuffle_scatter_probe_${SCAT_NAME}.json" ;;
      personret)  # undistorted retrieval of the five people's windows (no --n-control in its argparse)
        banner "01_probes person retrieval control | ${A}"
        py_gpu "${PIPE}/person_retrieval_control.py" --per-chrom 100 --n-patients 5 --patient-seed 11 \
            "${PROBE_ARGS[@]}" --out "${G}/person_retrieval_control_${A}.json" ;;
      *) echo "01_probes: unknown probe '${B}' in task '${T}'" >&2; exit 2 ;;
    esac ;;
esac
banner DONE
