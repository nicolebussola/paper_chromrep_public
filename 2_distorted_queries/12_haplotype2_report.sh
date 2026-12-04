#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
for M in ${HAP2_MODELS}; do
  case "${M}" in
    genos_eod|jepa131k) sharded_args "${M}"; ARGS=("${SHARGS[@]}") ;;
    *) TAG="${M}"; ARGS=(--model "${M}") ;;
  esac
  banner "12_haplotype2_report merge | ${M}"
  py_cpu "${PIPE}/sharded_embed.py" merge "${ARGS[@]}" --patient --hap 2 --tag "${TAG}_patient_hap2" \
      --n-shards "$(shard_count "${M}" patient)"
done
banner "12_haplotype2_report haplotype 1 vs 2"
py_cpu "${PIPE}/hap_pair_distance.py" | tee "${G}/stdout/hap_pair_distance${CR_SUFFIX:-}.txt"
banner DONE
