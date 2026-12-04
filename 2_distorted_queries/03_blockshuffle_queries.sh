#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
require "${G}/shuffle_pair_probe_zeroshot.json" "${G}/refwin_hyena_zeroshot_full.npz"
banner "03_blockshuffle_queries regenerate block-shuffle queries"
py_gpu "${PIPE}/blockshuffle_queries.py"
banner "03_blockshuffle_queries verify against the probe's own numbers"
py_gpu "${PIPE}/blockshuffle_verify.py" | tee "${G}/stdout/blockshuffle_verify.txt"
if grep -q MISMATCH "${G}/stdout/blockshuffle_verify.txt" || ! grep -q "MATCH: same queries" "${G}/stdout/blockshuffle_verify.txt"; then
  echo "03_blockshuffle_queries: block-shuffle replay does not MATCH the probe; do not run 2_distorted_queries/05_sharded_embed blk" >&2; exit 3
fi
banner DONE
