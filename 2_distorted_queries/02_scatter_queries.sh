#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
SRC="${G}/shuffle_scatter_probe_zeroshot.json"
require "${SRC}" "${G}/refwin_hyena_zeroshot_full.npz"
banner "02_scatter_queries scatter BLAST prep (bases_changed checked against ${SRC##*/})"
py_cpu "${PIPE}/scatter_blast.py" prep --embedding-json "${SRC}"
banner DONE
