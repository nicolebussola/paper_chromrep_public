#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "03_blast_reference_summary summarize reference-arm BLAST"
py_cpu "${PIPE}/manipulation_blast.py" summarize
banner DONE
