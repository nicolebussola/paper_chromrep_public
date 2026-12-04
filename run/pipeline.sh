# The pipeline as data: one row per step, per stage, in an order where every step comes
# after the steps it needs.  Sourced by run_local.sh and by scheduler examples.
#
#   KEY | step script (from the repo root) | tasks (first argument: a range such as 1-30, or empty) | VAR=value ... | needs
#
# A key in `needs` written ~KEY only needs that step to have ended, not to have succeeded.

# shellcheck source=lib_tables.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib_tables.sh"

STAGES="reference_windows distorted_queries chromosome_identity distortion layers benchmarks"
POSSENS_MODELS="hyena_zeroshot jepa131k caduceus ntv3 genos_eod"
MERGES="sharded_merge_genos sharded_merge_genos_eod sharded_merge_jepa131k"

table_reference_windows() {
  local d=1_reference_windows
  echo "embed_reference|${d}/01_embed_reference.sh|1-4|||"
  echo "composition|${d}/02_composition.sh|||embed_reference|"
  echo "embed_random_init|${d}/03_embed_random_init.sh|1-4|||"
}

table_distorted_queries() {
  local d=2_distorted_queries m st deps
  echo "probes|${d}/01_probes.sh|1-$(probe_count)||embed_reference|"
  echo "scatter_queries|${d}/02_scatter_queries.sh|||probes|"
  echo "blockshuffle_queries|${d}/03_blockshuffle_queries.sh|||probes|"
  echo "haplotype_cache|${d}/04_haplotype_cache.sh|1-22||embed_reference|"
  for m in ${SHARDED_MODELS}; do
    for st in ${SHARDED_STAGES}; do
      case "${st}" in
        base)  deps="embed_reference scatter_queries haplotype_cache" ;;
        extra) deps="embed_reference" ;;
        s30)   deps="scatter_queries" ;;
        blk)   deps="blockshuffle_queries" ;;
      esac
      echo "sharded_embed_${m}_${st}|${d}/05_sharded_embed.sh|1-$(shard_count "${m}" "${st}")|MODEL=${m} STAGE=${st}|${deps}|"
    done
  done
  for m in ${SHARDED_MODELS}; do
    for st in patdist patdist2; do
      echo "sharded_people_${m}_${st}|${d}/06_sharded_people.sh|1-$(shard_count "${m}" "${st}")|MODEL=${m} STAGE=${st}|haplotype_cache|"
    done
  done
  for m in ${PATIENT_EMBED_MODELS}; do
    echo "people_embed_${m}|${d}/07_people_embed.sh|1-$(shard_count "${m}" patient)|MODEL=${m}|embed_reference haplotype_cache|"
  done
  for m in ${SHARDED_MODELS}; do
    deps="composition sharded_embed_${m}_base sharded_embed_${m}_extra sharded_embed_${m}_s30 sharded_embed_${m}_blk"
    deps="${deps} sharded_people_${m}_patdist sharded_people_${m}_patdist2"
    if [ "${m}" = genos_eod ]; then deps="${deps} sharded_merge_genos"; fi   # checked against the genos run
    echo "sharded_merge_${m}|${d}/08_sharded_merge.sh||MODEL=${m}|${deps}|"
  done
  echo "sharded_tables|${d}/09_sharded_tables.sh|||${MERGES} people_embed_hyena_zeroshot people_embed_caduceus people_embed_ntv3|"
  echo "haplotype2_cache|${d}/10_haplotype2_cache.sh|1-22||embed_reference|"
  deps=""
  for m in ${HAP2_MODELS}; do
    echo "haplotype2_embed_${m}|${d}/11_haplotype2_embed.sh|1-$(shard_count "${m}" patient)|MODEL=${m}|haplotype2_cache|"
    deps="${deps} haplotype2_embed_${m}"
  done
  # haplotype 1 comes from the probes' patient runs (merged in 09) and the sharded merges
  echo "haplotype2_report|${d}/12_haplotype2_report.sh|||${deps# } sharded_tables sharded_merge_genos_eod sharded_merge_jepa131k|"
  # stage 1's random-weight Genos (task 5) is checked against the stored pretrained Genos files, which stage 2 writes
  echo "embed_random_init_genos|1_reference_windows/03_embed_random_init.sh|5||embed_reference sharded_merge_genos sharded_merge_genos_eod|"
}

table_chromosome_identity() {
  local d=3_chromosome_identity
  echo "classifiers|${d}/01_classifiers.sh|1-$(clf_count)||embed_reference composition ${MERGES}|"
  echo "classifier_merge|${d}/02_classifier_merge.sh|||classifiers|"
  echo "raw_vs_norm|${d}/03_raw_vs_norm.sh|||embed_reference composition ${MERGES}|"
  echo "identity_figures|${d}/04_figures.sh|||composition classifier_merge sharded_tables|"
  echo "random_init_chrom|${d}/05_random_init.sh|||composition embed_reference embed_random_init embed_random_init_genos|"
}

table_distortion() {
  local d=4_distortion m deps=""
  echo "blast_prep|${d}/01_blast_prep.sh|||embed_reference|"
  echo "blast_reference|${d}/02_blast_reference.sh|1-22||blast_prep|"
  echo "blast_reference_summary|${d}/03_blast_reference_summary.sh|||blast_reference|"
  echo "blast_scatter|${d}/04_blast_scatter.sh|1-8||scatter_queries blast_prep|"
  echo "blast_scatter_summary|${d}/05_blast_scatter_summary.sh|||blast_scatter|"
  echo "blast_people_cache|${d}/06_blast_people_cache.sh|1-22||embed_reference|"
  echo "blast_people_queries|${d}/07_blast_people_queries.sh|||blast_people_cache|"
  echo "blast_people|${d}/08_blast_people.sh|1-110||blast_people_queries blast_prep|"
  echo "blast_people_summary|${d}/09_blast_people_summary.sh|||blast_people|"
  echo "kmer_retrieval|${d}/10_kmer_retrieval.sh|||embed_reference composition blast_prep blast_people_queries scatter_queries|"
  echo "own_next_window|${d}/11_own_next_window.sh|||probes ${MERGES} sharded_tables|"
  for m in ${POSSENS_MODELS}; do
    echo "position_sensitivity_${m}|${d}/12_position_sensitivity.sh|1-10|MODEL=${m}|embed_reference sharded_merge_genos_eod sharded_merge_jepa131k|"
    deps="${deps} position_sensitivity_${m}"
  done
  echo "position_summary|${d}/13_position_summary.sh|||${deps# }|"
  echo "miss_records|${d}/14_miss_records.sh|1-16||embed_reference|"
  echo "miss_pool|${d}/15_miss_pool.sh|||~miss_records ${MERGES}|"
  echo "distortion_tables|${d}/16_tables.sh|||own_next_window embed_reference composition probes blast_reference_summary blast_scatter_summary blast_people_summary sharded_tables|"
  echo "distortion_figures|${d}/17_figures.sh|||distortion_tables composition blast_scatter_summary kmer_retrieval|"
  echo "shuffle_miss_distance|${d}/18_shuffle_miss_distance.sh|1-12||miss_pool blockshuffle_queries scatter_queries|"
  echo "shuffle_miss_summary|${d}/19_shuffle_miss_summary.sh|||shuffle_miss_distance|"
  echo "shuffle_miss_repeats|${d}/20_shuffle_miss_repeats.sh|||shuffle_miss_distance composition|"
  echo "shuffle_miss_context|${d}/21_shuffle_miss_context.sh|||shuffle_miss_distance composition|"
  echo "shuffle_miss_percentile|${d}/22_shuffle_miss_percentile.sh|||shuffle_miss_distance composition|"
  echo "paper_numbers|${d}/23_paper_numbers.sh|||miss_pool shuffle_miss_distance composition probes ${MERGES}|"
}

table_layers() {
  local d=5_layers
  echo "layers_probe_models|${d}/01_layers_probe_models.sh|1-3||embed_reference|"
  echo "layers_sharded|${d}/02_layers_sharded.sh|||layers_probe_models ${MERGES}|"
  echo "layers_figure|${d}/03_figure.sh|||layers_sharded|"
}

table_benchmarks() {
  local d=6_benchmarks
  echo "bench_prep|${d}/01_prep.sh|1-5|||"
  echo "bench_embed|${d}/02_embed.sh|1-25||bench_prep|"
  echo "bench_probe|${d}/03_probe.sh|1-5||~bench_embed|"
  echo "bench_report|${d}/04_report.sh|||bench_probe|"
}

table_all() { local x; for x in ${STAGES}; do "table_${x}"; done; }

pipeline_table() {   # pipeline_table <stage|all>: the rows; a stage may be given as 4, 4_distortion or distortion
  local s="${1#[0-9]_}"
  case "$1" in [1-6]) s="$(echo ${STAGES} | cut -d' ' -f"$1")" ;; esac
  case " ${STAGES} all " in
    *" ${s} "*) "table_${s}" ;;
    *) echo "unknown stage '$1' (1-6, or: ${STAGES} all)" >&2; return 2 ;;
  esac
}
