#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
run_logged plot_chrom_centroid_gc_dotplot                         # Fig. 1b
run_logged plot_refwin22_chrom_figure --clf lr --families --resid --order gc --ks 1 8 all   # Fig. 2
run_logged plot_refwin22_chrom_curves --resid                     # Supp. Fig. 3 (RF and XGBoost; c, d composition removed)
run_logged crossmodel_chrom_centroids                             # earlier draft, not in the current manuscript
run_logged chrom_centroid_robustness                               # Supp. Fig. 1
run_logged plot_patient_chrom_umap --subset 0.9 --size 5 --out "${CR_FIGURES}/patient_chrom_umap_7configs_s90"   # Fig. 1a
banner DONE
