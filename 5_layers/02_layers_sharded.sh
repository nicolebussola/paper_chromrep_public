#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
require "${G}/layer_chrom_hyena.npz" "${G}/genos/db.npz" "${G}/${CR_JEPA_RETRAIN_TAG}/db.npz"
banner "02_layers_sharded layers from the Genos database"
py_cpu "${PIPE}/genos_layer_chrom.py" --tag genos --name genos
if [ -f "${G}/genoseod/db.npz" ]; then   # Genos last token at <EOD>; its `last` is the paper's
  banner "02_layers_sharded layers from the Genos <EOD> database"
  py_cpu "${PIPE}/genos_layer_chrom.py" --tag genoseod --name genoseod
fi
banner "02_layers_sharded layers from the JEPA-retrain database (${CR_JEPA_RETRAIN_TAG})"
py_cpu "${PIPE}/genos_layer_chrom.py" --tag "${CR_JEPA_RETRAIN_TAG}" --name jepa131k
banner DONE
