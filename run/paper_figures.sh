#!/bin/bash
# Assemble the paper's figures under their paper names, from the outputs of stages 3-5:
#   bash run/paper_figures.sh            -> ${CR_FIGURES}/paper/Fig1..Fig5, SuppFig1..SuppFig4 (.png and .pdf)
# Run after stages 3, 4 and 5 (their figure steps). Replots nothing: Fig. 1 and Fig. 4 are assembled from panels by
# run/compose_figure.py, the others are copied. A missing panel is reported and that figure skipped.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh" || exit 2
F="${CR_FIGURES}"; S="${CR_SUFFIX:-}"; P="${F}/paper"
mkdir -p "${P}"
banner "paper_figures -> ${P}"

have() { local f; for f in "$@"; do [ -s "${f}" ] || { echo "  missing ${f}"; return 1; }; done; }
compose() { py_cpu "${CR_RUN}/compose_figure.py" "$@"; }
copy() {  # copy <paper name> <source without extension>: .pdf and .png when present
  local n="$1" src="$2" e ok=0
  for e in pdf png; do [ -s "${src}.${e}" ] && cp "${src}.${e}" "${P}/${n}.${e}" && ok=1; done
  [ "${ok}" = 1 ] && echo "  ${n} <- ${src}" || echo "  ${n}: missing ${src}.pdf/.png"
}

# Fig. 1: a participant chromosome UMAPs, b distance from chr4 vs GC, c final-layer same-chromosome rate
A="${F}/patient_chrom_umap_7configs_s90${S}.pdf"; B="${G}/fig_chrom_centroid_gc_dotplot_euclid${S}.pdf"
C="${F}/fig_final_layer_rate${S}.pdf"
have "${A}" "${B}" "${C}" && compose "${P}/Fig1" "a=${A}" / "b=${B}" "c=${C}"
# Fig. 2: chromosome classifiers, logistic regression (a curves, b confusion matrices)
copy Fig2 "${G}/summary/refwin22_chrom_figure${S}_lr_fam_resid_gc_1-8-all"
# Fig. 3: the distortion pipeline (a drawn schematic, kept in the repo)
cp "${CR_REPO}/2_distorted_queries/distortion_pipeline.png" "${P}/Fig3.png" && echo "  Fig3 <- 2_distorted_queries"
# Fig. 4: a recovery under shift and truncation, b where mismatches land (300 pooled per configuration)
A="${F}/fig_manipulations_reference${S}_position.pdf"; B="${F}/fig_miss_chords${S}_pooled.pdf"
have "${A}" "${B}" && compose "${P}/Fig4" "a=${A}" / "b=${B}"
# Fig. 5: shuffled sequences (a recovery and true match, b embedding match, c distinct matches, d ring)
copy Fig5 "${F}/fig_shuffle_miss_percentile${S}"
# Supplementary figures
copy SuppFig1 "${F}/fig_chrom_centroid_robustness${S}"
copy SuppFig2 "${F}/fig_layer_rates${S}"
copy SuppFig3 "${G}/summary/refwin22_chrom_curves${S}_rf-xgb_resid"
copy SuppFig4 "${F}/random_init_chrom_umap${S}"
banner DONE
