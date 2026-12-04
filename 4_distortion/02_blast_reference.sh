#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
C="${TASK:?pass the task index as the first argument [1-22]}"
banner "02_blast_reference megablast chr${C}"
py_cpu "${PIPE}/manipulation_blast.py" blast --chrom "${C}" --threads "${NT}"
banner DONE
