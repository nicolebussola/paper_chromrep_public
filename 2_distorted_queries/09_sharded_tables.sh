#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
banner "09_sharded_tables sharded rows of the reference distortion table"
# genoseod:genos_eod:last = Genos last token at <EOD>
EOD=(); [ -f "${G}/sharded_retrieval_genoseod.json" ] && EOD=(genoseod:genos_eod:last)
py_cpu "${PIPE}/sharded_to_manip_csv.py" --runs genos:genos:mean \
    ${EOD[@]+"${EOD[@]}"} "${CR_JEPA_RETRAIN_TAG}:jepa131k:mean"
for m in ${PATIENT_EMBED_MODELS}; do
  banner "09_sharded_tables merge patient-only run | ${m}"
  py_cpu "${PIPE}/sharded_embed.py" merge --model "${m}" --patient --tag "${m}_patient" \
      --n-shards "$(shard_count "${m}" patient)"
done
banner DONE
