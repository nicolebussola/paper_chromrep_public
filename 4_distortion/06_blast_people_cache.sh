#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
C="${TASK:?pass the task index as the first argument [1-22]}"
require "${G}/refwin_hyena_zeroshot_full.npz"
banner "06_blast_people_cache patient BLAST cache chr${C}"
py_cpu "${PIPE}/manipulation_blast_patient.py" cache --chrom "${C}"
banner DONE
