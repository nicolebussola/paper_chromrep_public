#!/bin/bash
# Download the stage 6 benchmark files into ${CR_PROJECT}/data/benchmarks (chromrep.paths.BENCH_RAW).
# Run once, on a machine with internet access; the pipeline steps themselves never download anything.
set -euo pipefail
DEST="${CR_PROJECT:?set CR_PROJECT (source env.sh)}/data/benchmarks"
NT=https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised/resolve/main
GB=https://raw.githubusercontent.com/ML-Bioinfo-CEITEC/genomic_benchmarks/main/datasets

for t in promoter_all enhancers H3K4me3 H3K36me3; do
  mkdir -p "${DEST}/nt_revised/${t}"
  for s in train test; do
    curl -fsSL -o "${DEST}/nt_revised/${t}/${s}.fna" "${NT}/${t}/${s}.fna"
  done
done
for s in train test; do
  for c in positive negative; do
    mkdir -p "${DEST}/genomic_benchmarks/human_ocr_ensembl/${s}"
    curl -fsSL -o "${DEST}/genomic_benchmarks/human_ocr_ensembl/${s}/${c}.csv.gz" \
      "${GB}/human_ocr_ensembl/${s}/${c}.csv.gz"
  done
done

# regulatory annotations that matched-background negatives (set B) must not overlap
A="${DEST}/annotations"
mkdir -p "${A}"
ENC=https://www.encodeproject.org
curl -fsSL -o "${A}/ccre_v4_ENCFF420VPZ.bed.gz" "${ENC}/files/ENCFF420VPZ/@@download/ENCFF420VPZ.bed.gz"
curl -fsSL -o "${A}/gencode.v44.basic.annotation.gtf.gz" \
  https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/gencode.v44.basic.annotation.gtf.gz
PY="${CR_PYTHON:-python3}"
for mark in H3K4me3 H3K36me3; do
  mkdir -p "${A}/k562_${mark}"
  curl -fsSL "${ENC}/search/?type=File&file_format=bed&output_type=pseudoreplicated+peaks&assembly=GRCh38&biosample_ontology.term_name=K562&target.label=${mark}&status=released&format=json&field=accession&limit=all" \
    | env -u PYTHONPATH -u PYTHONHOME "${PY}" -c 'import json,sys; print("\n".join(f["accession"] for f in json.load(sys.stdin)["@graph"]))' \
    > "${A}/k562_${mark}/accessions.txt"
  while read -r acc; do
    curl -fsSL -o "${A}/k562_${mark}/${acc}.bed.gz" "${ENC}/files/${acc}/@@download/${acc}.bed.gz"
  done < "${A}/k562_${mark}/accessions.txt"
done
find "${DEST}" -type f -exec ls -l {} \;
