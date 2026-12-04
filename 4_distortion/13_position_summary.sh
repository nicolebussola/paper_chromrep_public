#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "13_position_summary position sensitivity | analysis"
py_cpu "${PIPE}/position_sensitivity.py" analyze | tee "${G}/stdout/position_sensitivity${CR_SUFFIX:-}.txt"
banner DONE
