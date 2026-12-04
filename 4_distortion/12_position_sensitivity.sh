#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
K="${TASK:?pass the task index as the first argument [1-10]}"
banner "12_position_sensitivity position sensitivity | ${MODEL:?MODEL not set} | shard ${K}/10"
py_gpu "${PIPE}/position_sensitivity.py" run --model "${MODEL}" --shard $(( K - 1 )) --n-shards 10
banner DONE
