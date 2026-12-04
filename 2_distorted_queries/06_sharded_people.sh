#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
sharded_args "${MODEL:?MODEL not set (genos genos_eod jepa131k)}"
ST="${STAGE:?STAGE not set (patdist patdist2)}"
case "${ST}" in patdist|patdist2) ;; *) echo "06_sharded_people: STAGE must be patdist or patdist2" >&2; exit 2 ;; esac
stage_flag "${ST}"
N="$(shard_count "${MODEL}" "${ST}")"
K="${TASK:?pass the task index as the first argument [1-${N}]}"
require "${G}/hapcache/chr1.npz" "${G}/hapcache/chr22.npz"
if [ "${MODEL}" = jepa131k ]; then require "${CR_JEPA_RETRAIN}"; fi
if [ "${MODEL}" = genos_eod ]; then require "${CR_GENOS}"; fi
banner "06_sharded_people patient distortions | ${MODEL} | ${ST} | shard ${K}/${N}"
py_gpu "${PIPE}/sharded_embed.py" run --shard $(( K - 1 )) --n-shards "${N}" \
    "${STAGEFLAG[@]}" "${SHARGS[@]}" --tag "${TAG}${STAGEDIR}"
banner DONE
