#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
T=${TASK:?pass the task index as the first argument [1-5]}
banner "03_probe benchmark task ${T}"
py_cpu "${PIPE}/bench_probe.py" --task "${T}"
banner DONE
