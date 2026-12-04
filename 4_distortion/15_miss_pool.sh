#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "15_miss_pool export sharded records"
py_cpu "${PIPE}/miss_records.py" export
banner "15_miss_pool pool"
py_cpu "${PIPE}/miss_records.py" pool --exclude shift_65536 | tee "${G}/stdout/miss_records_pooled${CR_SUFFIX:-}.txt"
banner DONE
