# ---------------------------------------------------------------- the seven configurations
# keys as chromrep/configs.py spells them
# genos_eod = Genos last token read at an appended <EOD> (tag genoseod)
CONFIGS_7="zeroshot zeroshot_last jepa131k caduceus ntv3 genos genos_eod"

# ---------------------------------------------------------------- 2_distorted_queries/01_probes: per-condition probes (GPU)
# Four of the seven go through the probes.  jepa131k, genos and genos_eod are
# embedded by the sharded route (2_distorted_queries/05_sharded_embed-2_distorted_queries/08_sharded_merge) and read out of that database instead.
PROBE_CONFIGS="zeroshot zeroshot_last caduceus ntv3"
# per config: which probe, which arm.  personret = person_retrieval_control.py
PROBE_KINDS="shift:reference shift:patient truncation:reference truncation:patient shuffle:reference shuffle:patient scatter:reference personret:patient"
# per-query records for the miss figures (plot_miss_chords.py, miss_*.py):
#   shiftrec:<config>                 shift_pair_probe.py --shifts 4096 --records
#   chord:<config>:<--only condition> truncation_pair_probe.py --only ... --records
RECORD_TASKS="shiftrec:zeroshot shiftrec:zeroshot_last shiftrec:caduceus shiftrec:ntv3 chord:zeroshot:suffix:126976 chord:zeroshot_last:suffix:114688 chord:ntv3:suffix:114688"

# probe_task N -> prints the N-th (1-based) task: "<config>:<kind>:<arm>" or a RECORD_TASKS entry
probe_tasks() {
  local c k
  for c in ${PROBE_CONFIGS}; do for k in ${PROBE_KINDS}; do echo "${c}:${k}"; done; done
  for k in ${RECORD_TASKS}; do echo "${k}"; done
}
probe_task() { probe_tasks | sed -n "${1}p"; }
probe_count() { probe_tasks | wc -l | tr -d ' '; }

# ---------------------------------------------------------------- 2_distorted_queries/05_sharded_embed: sharded runs (GPU)
# genos_eod = Genos read at an appended <EOD> (tag genoseod); its merge (2_distorted_queries/08_sharded_merge) checks its
# mean vectors against the genos run, so sharded_merge_genos_eod waits for sharded_merge_genos.
SHARDED_MODELS="genos genos_eod jepa131k"
SHARDED_STAGES="base extra s30 blk"
# Shard count per (model, stage).  The merge MUST use the count the run used
# (shard files are named shard<k>of<NNN>), so 2_distorted_queries/05_sharded_embed, 2_distorted_queries/06_sharded_people and 2_distorted_queries/08_sharded_merge all read it here.
shard_count() {
  case "$1:$2" in
    genos:base)        echo 30 ;;
    genos:extra)       echo 25 ;;
    genos:s30)         echo 10 ;;
    genos:blk)         echo 25 ;;
    genos_eod:base)    echo 30 ;;   # genos_eod: Genos + <EOD>, mirrors genos
    genos_eod:extra)   echo 25 ;;
    genos_eod:s30)     echo 10 ;;
    genos_eod:blk)     echo 25 ;;
    jepa131k:base)     echo 20 ;;
    jepa131k:extra)    echo 20 ;;
    jepa131k:s30)      echo 10 ;;
    jepa131k:blk)      echo 20 ;;
    *:patdist|*:patdist2) echo 40 ;;
    *:patient)         echo 10 ;;   # 2_distorted_queries/07_people_embed, hyena_zeroshot / caduceus / ntv3
    *) echo "shard_count: unknown $1:$2" >&2; return 2 ;;
  esac
}
# patient-only sharded runs: the people's undistorted vectors, never saved by the probes
PATIENT_EMBED_MODELS="hyena_zeroshot caduceus ntv3"
# haplotype 2 of the same people, undistorted (11_haplotype2_embed): these five runs cover the seven
# configurations (hyena_zeroshot mean + last token, genos_eod mean + <EOD>)
HAP2_MODELS="hyena_zeroshot caduceus ntv3 genos_eod jepa131k"

# ---------------------------------------------------------------- 3_chromosome_identity/01_classifiers: chromosome classifier (CPU)
# classifier keys of refwin22_chrom_resolution.py --model
CLF_MODELS="zeroshot zeroshot_last jepa131k caduceus ntv3 genos genos_eod"
#   rf_cm   random forest + confusion matrices    -> refwin22_chrom_resolution_<m>_cm.json, refwin22_chrom_confusion_<m>.npz
#   xgb_cm  XGBoost + confusion                   -> ..._<m>_xgb_cm.json, ..._confusion_<m>_xgb.npz
#   lr_cm   logistic regression + confusion, with the 4-mers + repeat families arm (--families)
CLF_RUNS="rf_cm xgb_cm lr_cm"
# The 4-mers + repeat-families arm under RF and XGB: a part run (--families --arms kmer4_plus_fam)
# folded in by merge_refwin22_parts.py --clf rf|xgb.  The arm uses no embedding and the draws
# depend only on (chrom, start), so it is the same for every model; plot_refwin22_chrom_curves.py
# reads it from the zeroshot run only.
FAM_MODELS="zeroshot"
FAM_CLFS="rf xgb"
# lr_inc: does the embedding add to composition? LR part run (--incremental) per model, folded into
# the lr_cm run by merge_refwin22_parts.py --clf lr; listed last so the earlier task indices never move
clf_tasks() {
  local m r
  for m in ${CLF_MODELS}; do for r in ${CLF_RUNS}; do echo "${m}:${r}"; done; done
  for m in ${FAM_MODELS}; do for r in ${FAM_CLFS}; do echo "${m}:${r}_fam"; done; done
  for m in ${CLF_MODELS}; do echo "${m}:lr_inc"; done
  # rf_inc / xgb_inc: the composition-removed arm under RF and XGBoost (Supp. Fig. 3 c, d); appended, so
  # every earlier index stays put
  for r in rf_inc xgb_inc; do for m in ${CLF_MODELS}; do echo "${m}:${r}"; done; done
}
clf_task() { clf_tasks | sed -n "${1}p"; }
clf_count() { clf_tasks | wc -l | tr -d ' '; }
