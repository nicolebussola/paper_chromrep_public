#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
C="${TASK:?pass the task index as the first argument [1-22]}"
require "${G}/refwin_hyena_zeroshot_full.npz"
banner "10_haplotype2_cache haplotype 2 cache chr${C}"
py_cpu "${PIPE}/sharded_embed.py" cache --hap 2 --chrom "${C}"
banner DONE
