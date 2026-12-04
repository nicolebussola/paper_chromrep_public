#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
T=${TASK:?pass the task index as the first argument [1-45]}
banner "02_embed benchmark (task, configuration) ${T}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
py_gpu "${PIPE}/bench_embed.py" --index "${T}"
banner DONE
