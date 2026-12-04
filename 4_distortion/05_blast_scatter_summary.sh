#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "05_blast_scatter_summary summarize scatter BLAST"
py_cpu "${CR_REPO}/2_distorted_queries/scatter_blast.py" summarize
banner DONE
