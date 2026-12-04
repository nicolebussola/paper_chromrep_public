#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
require "${G}/refwin_hyena_zeroshot_full.npz" "${G}/refwin22_composition.npz" \
        "${CR_BLAST_WORK}/queries_meta.json" "${CR_OUT}/data/blast22_patient/queries_meta.json"
banner "10_kmer_retrieval 4-mer retrieval under distortion"
py_cpu "${PIPE}/manipulation_kmer.py" | tee "${G}/stdout/manipulation_kmer${CR_SUFFIX:-}.txt"
py_cpu "${PIPE}/manipulation_kmer.py" --table | tee "${G}/stdout/manipulation_kmer_table${CR_SUFFIX:-}.txt"
banner DONE
