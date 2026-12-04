#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
for s in refwin22_self_retrieval reference_manipulation_table patient_manipulation_table \
         distortion_rank_table; do
  banner "16_tables ${s}"
  py_cpu "${PIPE}/${s}.py" | tee "${G}/stdout/${s}${CR_SUFFIX:-}.txt"
done
banner DONE
