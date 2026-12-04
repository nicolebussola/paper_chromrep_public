#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
M="${MODEL:?MODEL not set (${HAP2_MODELS})}"
N="$(shard_count "${M}" patient)"
K="${TASK:?pass the task index as the first argument [1-${N}]}"
require "${G}/refwin_hyena_zeroshot_full.npz" "${G}/hapcache_hap2/chr1.npz" "${G}/hapcache_hap2/chr22.npz"
case "${M}" in
  genos_eod|jepa131k) sharded_args "${M}"; ARGS=("${SHARGS[@]}") ;;
  *) TAG="${M}"; ARGS=(--model "${M}") ;;
esac
banner "11_haplotype2_embed people's haplotype 2 | ${M} | shard ${K}/${N}"
py_gpu "${PIPE}/sharded_embed.py" run "${ARGS[@]}" --patient --hap 2 --tag "${TAG}_patient_hap2" \
    --shard $(( K - 1 )) --n-shards "${N}"
banner DONE
