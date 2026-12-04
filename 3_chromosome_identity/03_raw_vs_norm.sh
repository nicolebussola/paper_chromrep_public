#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "03_raw_vs_norm chromosome order, raw vs normalised"
py_cpu "${PIPE}/chrom_order_raw_vs_norm.py" | tee "${G}/stdout/chrom_order_raw_vs_norm${CR_SUFFIX:-}.txt"
banner DONE
