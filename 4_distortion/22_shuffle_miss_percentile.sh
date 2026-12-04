#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "22_shuffle_miss_percentile"
py_cpu "${PIPE}/shuffle_miss_percentile.py" | tee "${G}/stdout/shuffle_miss_percentile${CR_SUFFIX:-}.txt"
banner DONE
