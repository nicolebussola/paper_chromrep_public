#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "23_paper_numbers"
py_cpu "${PIPE}/miss_counts_shift_trunc.py" | tee "${G}/stdout/miss_counts_shift_trunc${CR_SUFFIX:-}.txt"
py_cpu "${PIPE}/shuffle_miss_medians.py" | tee "${G}/stdout/shuffle_miss_medians${CR_SUFFIX:-}.txt"
banner DONE
