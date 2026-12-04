#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
sharded_args "${MODEL:?MODEL not set (genos genos_eod jepa131k)}"
require "${G}/refwin_hyena_zeroshot_full.npz" "${G}/refwin22_composition.npz"
MERGE=(py_cpu "${PIPE}/sharded_embed.py" merge "${SHARGS[@]}")

banner "08_sharded_merge merge staged conditions | ${MODEL}"
for st in extra s30 blk; do
  stage_flag "${st}"
  "${MERGE[@]}" --n-shards "$(shard_count "${MODEL}" "${st}")" "${STAGEFLAG[@]}" --tag "${TAG}${STAGEDIR}"
done
mkdir -p "${G}/${TAG}"
for d in "${TAG}_extra" "${TAG}_s30" "${TAG}_blk"; do
  for f in "${G}/${d}"/*.npz; do
    case "$(basename "${f}")" in shard*) continue ;; esac
    # -f: on a rerun the staged merge is the authoritative copy of its conditions
    # (stage and base condition names never overlap)
    cp -f "${f}" "${G}/${TAG}/" && echo "  ${d}/$(basename "${f}") -> ${TAG}/"
  done
done

banner "08_sharded_merge merge the base run and export refwin/chord records | ${MODEL}"
"${MERGE[@]}" --n-shards "$(shard_count "${MODEL}" base)" --tag "${TAG}"

banner "08_sharded_merge retrieval at every layer | ${MODEL}"
py_cpu "${PIPE}/sharded_retrieval_report.py" --tag "${TAG}" --all-layers

banner "08_sharded_merge adapters to the probe json layout | ${MODEL}"
case "${MODEL}" in
  genos)    ADAPT=("genos:mean") ;;
  jepa131k) ADAPT=("jepa131k:mean") ;;
  genos_eod) ADAPT=("genoseod_last:last") ;;
esac
for spec in "${ADAPT[@]}"; do
  nm="${spec%%:*}"; pool="${spec##*:}"
  py_cpu "${PIPE}/sharded_to_probe_json.py" --tag "${TAG}" --name "${nm}" --pool "${pool}"
  js="${G}/shuffle_scatter_probe_${nm}.json"
  src="$(py_cpu -c 'import json,sys; print(json.load(open(sys.argv[1])).get("source",""))' "${js}")" \
    || { echo "08_sharded_merge: ${js} not written" >&2; exit 3; }
  [ "${src}" = "sharded_retrieval_${TAG}.json" ] \
    || { echo "08_sharded_merge: ${js} holds '${src}', not this run (sharded_to_probe_json refused); move it aside and rerun" >&2; exit 3; }
done

banner "08_sharded_merge patient distortions: merge and score | ${MODEL}"
for st in patdist patdist2; do
  stage_flag "${st}"
  "${MERGE[@]}" --n-shards "$(shard_count "${MODEL}" "${st}")" "${STAGEFLAG[@]}" --tag "${TAG}${STAGEDIR}"
done
# sharded_patient_report.py reads one directory (<tag>_patdist): move the 114,688 pair in
cp -fv "${G}/${TAG}_patdist2"/patdist_*114688_*.npz "${G}/${TAG}_patdist/"
PATOUT=(); POOLS=(mean)   # genos_eod: its last token, in its own CSV
if [ "${MODEL}" = genos_eod ]; then PATOUT=(--out "${G}/patient_manipulation_table_sharded_${TAG}.csv"); POOLS=(last); fi
for pool in "${POOLS[@]}"; do
  py_cpu "${PIPE}/sharded_patient_report.py" --tag "${TAG}" --name "${NAME}" --pool "${pool}" ${PATOUT[@]+"${PATOUT[@]}"}
done

if [ "${MODEL}" = genos_eod ]; then
  banner "08_sharded_merge Genos <EOD> last-token self-retrieval (margins are printed, not stored)"
  py_cpu "${PIPE}/self_retrieval_check.py" --tag "${TAG}" --pool last | tee "${G}/stdout/self_retrieval_check_${TAG}_last.txt"
  banner "08_sharded_merge Genos <EOD>: its mean pooling must reproduce the genos run's"
  # Genos is causal, so a token appended after the window cannot change the states before it.
  # Fails the job below cosine 0.99.
  py_cpu - "${G}" "${TAG}" <<'PYEOF' | tee "${G}/stdout/${TAG}_reproduces_genos.txt"
import sys
from pathlib import Path
import numpy as np
G, tag = Path(sys.argv[1]), sys.argv[2]
bad = 0
for mine, theirs in ((f"refwin_{tag}_full.npz", "refwin_genos_full.npz"),):
    if not (G / theirs).exists():
        print(f"{theirs} absent: check skipped"); continue
    a, b = np.load(G / mine, allow_pickle=True), np.load(G / theirs, allow_pickle=True)
    assert np.array_equal(a["chrom"], b["chrom"]) and np.array_equal(a["chunk_start"], b["chunk_start"]), "window order differs"
    A, B = (np.asarray(x["emb"], np.float64) for x in (a, b))
    c = (A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
    ok = np.isfinite(c)
    print(f"{mine} vs {theirs}: {ok.sum():,} windows, {(~ok).sum():,} non-finite, cosine min {c[ok].min():.6f} "
          f"median {np.median(c[ok]):.6f}")
    bad += (~ok).any() or c[ok].min() < 0.99
sys.exit(4 if bad else 0)
PYEOF
fi
banner DONE
