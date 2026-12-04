# 3 · Chromosome identity

Needs stages 1 and 2.

```bash
run/run_local.sh 3                 # or: examples/lsf/submit.sh 3
```

## Steps

| Step | What it does | Writes | Time |
|---|---|---|---|
| `01_classifiers.sh` | names the chromosome from averages of 1 … all windows, 5 folds of 10-window blocks | `G/refwin22_chrom_resolution_<m>{_cm,_xgb_cm,_lr_cm}.json`, `G/refwin22_chrom_confusion_<m>[_xgb,_lr].npz`, `G/refwin22_parts/` | RF ~6 h, XGB ≤ 8 h, LR up to a day |
| `02_classifier_merge.sh` | folds the 4-mers + repeat families arm into the RF and XGB runs, the incremental arms into the LR runs and the composition-removed arm into the RF and XGB runs; does the embedding add to composition; GC locality of the confusions | the same files, updated; `G/chrom_incremental.json`, `G/confusion_gc_locality_lr.json` | minutes |
| `03_raw_vs_norm.sh` | chromosome order on normalised and raw embeddings, 2,000 bootstraps | `G/chrom_order_raw_vs_norm.json` | < 2 h |
| `04_figures.sh` | Figs 1a, 1b and 2; Supp. Figs 1 and 3 | `G/fig_chrom_centroid_gc_dotplot_euclid.*`, `F/refwin22_chrom_figure_lr_fam_resid_gc_1-8-all.*`, `F/refwin22_chrom_curves_rf-xgb_resid.*`, `F/fig_chrom_centroid_robustness.*`, `F/fig_crossmodel_chrom_centroids_euclid.*`, `F/patient_chrom_umap_7configs_s90.*` | ≤ 6 h (UMAPs) |
| `05_random_init.sh` | pretrained vs random weights vs 4-mers for HyenaDNA (mean, last token), Caduceus, NTv3 and Genos (mean, `<EOD>`): GC $R^2$ (chromosomes held out), UMAPs; Supp. Fig. 4 and the untrained-model GC $R^2$ | `G/random_init_chrom.json`, `G/random_init_chrom_umap.npz`, `F/random_init_chrom_umap.*` | ≤ 6 h |

`F` = `$CR_OUT/figures`. Every classifier arm uses the same random draws and folds, and each
arm has its own fixed seed, so arms can be added or left out without changing the others.

## Scripts

| Script | What it does | Run by |
|---|---|---|
| `refwin22_chrom_resolution.py` | the classifier; `--families` adds the 4-mers + repeat families arm, `--incremental` the embedding beside it and the embedding with it regressed out | `01_classifiers.sh` |
| `chrom_incremental.py` | composition + embedding minus composition, paired over folds | `02_classifier_merge.sh` |
| `merge_refwin22_parts.py` | folds part runs (`--arms` / `--only-k`) into a model's full run | `02_classifier_merge.sh` |
| `confusion_gc_locality.py` | do naming errors follow GC? From the saved confusion matrices | `02_classifier_merge.sh` |
| `chrom_order_raw_vs_norm.py` | raw vs normalised ordering (robustness check (1) in the text; table (earlier draft; not in the current manuscript)) | `03_raw_vs_norm.sh` |
| `plot_chrom_centroid_gc_dotplot.py` | Fig. 1b | `04_figures.sh` |
| `plot_refwin22_chrom_figure.py` | Fig. 2 (a curves, b confusion matrices, c curves with composition removed) | `04_figures.sh` |
| `plot_resid_confusion.py` | confusion matrices behind Fig. 2c: each configuration's embedding and the same embedding with composition removed (not in the paper; run by hand) | — |
| `plot_refwin22_chrom_curves.py` | Supp. Fig. 3 (a, b random forest and XGBoost; c, d the same with composition removed) | `04_figures.sh` |
| `chrom_centroid_robustness.py` | Supp. Fig. 1 (Fig. 1b robustness: normalisation, sequences per chromosome, every pair) | `04_figures.sh` |
| `crossmodel_chrom_centroids.py` | earlier draft, not in the current manuscript | `04_figures.sh` |
| `plot_patient_chrom_umap.py` | Fig. 1a | `04_figures.sh` |
| `random_init_chrom.py` | Supp. Fig. 4 and the GC $R^2$ with and without pretraining | `05_random_init.sh` |
