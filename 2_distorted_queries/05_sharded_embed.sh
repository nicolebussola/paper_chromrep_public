#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
sharded_args "${MODEL:?MODEL not set (genos genos_eod jepa131k)}"
ST="${STAGE:?STAGE not set (base extra s30 blk)}"
stage_flag "${ST}"
N="$(shard_count "${MODEL}" "${ST}")"
K="${TASK:?pass the task index as the first argument [1-${N}]}"
[ "${K}" -ge 1 ] && [ "${K}" -le "${N}" ] || { echo "05_sharded_embed: shard ${K} outside 1..${N}" >&2; exit 2; }
require "${G}/refwin_hyena_zeroshot_full.npz"
if [ "${MODEL}" = jepa131k ]; then require "${CR_JEPA_RETRAIN}"; fi
if [ "${MODEL}" = genos ]; then require "${CR_GENOS}"; fi
if [ "${MODEL}" = genos_eod ]; then
  require "${CR_GENOS}"
  # the five people come from the hap cache; without it each shard re-reads 1.1 GB chunk files
  if [ "${ST}" = base ]; then require "${G}/hapcache/chr1.npz" "${G}/hapcache/chr22.npz"; fi
fi
case "${ST}" in
  base) require "${CR_BLAST_WORK}/scatter_q3.fa" "${CR_BLAST_WORK}/scatter_q4.fa" "${CR_BLAST_WORK}/scatter_q5.fa" ;;
  s30)  require "${CR_BLAST_WORK}/scatter_q6.fa" ;;
  blk)  require "${CR_BLAST_WORK}/blockshuf_start_4096.fa" ;;
esac
banner "05_sharded_embed sharded embed | ${MODEL} | ${ST} | shard ${K}/${N} -> ${TAG}${STAGEDIR}"
py_gpu "${PIPE}/sharded_embed.py" run --shard $(( K - 1 )) --n-shards "${N}" \
    ${STAGEFLAG[@]+"${STAGEFLAG[@]}"} "${SHARGS[@]}" --tag "${TAG}${STAGEDIR}"
banner DONE
