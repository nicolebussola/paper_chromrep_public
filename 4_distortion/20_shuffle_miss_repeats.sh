#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "20_shuffle_miss_repeats"
py_cpu "${PIPE}/shuffle_miss_repeats.py" | tee "${G}/stdout/shuffle_miss_repeats${CR_SUFFIX:-}.txt"
banner DONE
