#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "19_shuffle_miss_summary"
py_cpu "${PIPE}/shuffle_miss_distance.py" summarize | tee "${G}/stdout/shuffle_miss_distance${CR_SUFFIX:-}.txt"
banner DONE
