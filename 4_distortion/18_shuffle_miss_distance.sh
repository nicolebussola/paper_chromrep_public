#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
T=${TASK:?pass the task index as the first argument [1-12]}
banner "18_shuffle_miss_distance condition ${T}"
py_cpu "${PIPE}/shuffle_miss_distance.py" run --task "${T}"
banner DONE
