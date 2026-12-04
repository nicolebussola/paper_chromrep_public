#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "21_shuffle_miss_context"
py_cpu "${PIPE}/shuffle_miss_context.py" | tee "${G}/stdout/shuffle_miss_context${CR_SUFFIX:-}.txt"
banner DONE
