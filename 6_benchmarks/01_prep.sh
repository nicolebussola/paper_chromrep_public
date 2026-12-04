#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
T=${TASK:?pass the task index as the first argument [1-5]}
banner "01_prep benchmark task ${T}: original, matched-background and shuffled negatives"
py_cpu "${PIPE}/bench_data.py" --task "${T}"
banner DONE
