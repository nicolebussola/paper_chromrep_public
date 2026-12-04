#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "09_blast_people_summary summarize patient BLAST"
py_cpu "${PIPE}/manipulation_blast_patient.py" summarize
banner DONE
