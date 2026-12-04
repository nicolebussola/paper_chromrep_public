#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
require "${G}/refwin22_composition.npz"
run_logged random_init_chrom
banner DONE
