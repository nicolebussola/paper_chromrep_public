#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "07_blast_people_queries patient BLAST queries"
py_cpu "${PIPE}/manipulation_blast_patient.py" queries
banner DONE
