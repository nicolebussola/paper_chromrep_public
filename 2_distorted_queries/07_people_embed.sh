#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
M="${MODEL:?MODEL not set (hyena_zeroshot caduceus ntv3)}"
N="$(shard_count "${M}" patient)"
K="${TASK:?pass the task index as the first argument [1-${N}]}"
require "${G}/refwin_hyena_zeroshot_full.npz"
banner "07_people_embed patient windows | ${M} | shard ${K}/${N}"
py_gpu "${PIPE}/sharded_embed.py" run --model "${M}" --patient --tag "${M}_patient" \
    --shard $(( K - 1 )) --n-shards "${N}"
banner DONE
