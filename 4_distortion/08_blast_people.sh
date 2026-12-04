#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
IDX=$(( ${TASK:?pass the task index as the first argument [1-110]} - 1 ))
C=$(( IDX / 5 + 1 )); K=$(( IDX % 5 ))
banner "08_blast_people patient megablast chr${C} person ${K}"
py_cpu "${PIPE}/manipulation_blast_patient.py" blast --chrom "${C}" --patient "${K}" --threads "${NT}"
banner DONE
