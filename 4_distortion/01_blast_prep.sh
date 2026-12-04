#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
require "${G}/refwin_hyena_zeroshot_full.npz"
banner "01_blast_prep build BLAST database"
py_cpu "${PIPE}/build_refwin_blastdb.py"
banner "01_blast_prep reference-arm queries"
py_cpu "${PIPE}/manipulation_blast.py" queries
banner DONE
