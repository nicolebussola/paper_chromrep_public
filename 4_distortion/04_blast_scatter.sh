#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
K=$(( ${TASK:?pass the task index as the first argument [1-8]} - 1 ))
banner "04_blast_scatter scatter megablast, fraction index ${K}"
py_cpu "${CR_REPO}/2_distorted_queries/scatter_blast.py" blast --index "${K}" --threads "${NT}"
banner DONE
