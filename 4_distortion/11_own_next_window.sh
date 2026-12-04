#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
require "${PIPE}/shift_own_next_neither.py"
banner "11_own_next_window shift: own / next / neither"
py_cpu "${PIPE}/shift_own_next_neither.py"
banner DONE
