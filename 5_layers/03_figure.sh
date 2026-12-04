#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
# the panel reuses its caches without checking them against their inputs: start clean
rm -f "${G}"/layer_chrom_*_boot${CR_SUFFIX:-}.json "${G}/layer_umap_coords${CR_SUFFIX:-}.npz"
run_logged plot_layer_umap_panel                                  # layer UMAP panel (earlier draft, not in the current manuscript); writes the caches below
run_logged plot_final_layer_rate                                  # Fig. 1c (reads the caches the panel writes)
run_logged plot_layer_rates                                       # Supp. Fig. 2 (every layer, lines only)
banner DONE
