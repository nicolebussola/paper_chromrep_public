#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
case "${TASK:?pass the task index as the first argument [1-3]}" in
  1) M=hyena ;; 2) M=caduceus ;; 3) M=ntv3 ;;
  *) echo "01_layers_probe_models: index ${TASK} out of range [1-3]" >&2; exit 2 ;;
esac
require "${G}/refwin_hyena_zeroshot_full.npz"
banner "01_layers_probe_models layer sweep | ${M}"
py_gpu "${PIPE}/layer_chrom_umap.py" --model "${M}"
banner DONE
