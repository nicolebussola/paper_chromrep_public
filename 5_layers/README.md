# 5 · Layers

Does any layer of any model carry chromosome identity beyond composition? For 2,200
reference windows, the share of each window's 10 nearest neighbours on its own chromosome,
at every layer, with GC regressed out as a second curve.

**Paper:** Fig. 1c (final layer) and Supp. Fig. 2 (every layer). The layer UMAP panel is additional.

Needs stages 1 and 2.

```bash
run/run_local.sh 5                 # or: examples/lsf/submit.sh 5
```

## Steps

| Step | What it does | Writes | Time |
|---|---|---|---|
| `01_layers_probe_models.sh` |  embeds the windows at every layer; neighbour rate per layer | `G/layer_chrom_<m>.{npz,json}` | 1–3 h each |
| `02_layers_sharded.sh` |  the same for Genos, Genos `<EOD>` and HyenaDNA-JEPA, from their merged runs (every layer was kept) | `G/layer_chrom_{genos,genoseod,jepa131k}.{npz,json}` | < 1 h |
| `03_figure.sh` |  the layer panel (deletes its caches first), then Fig. 1c and Supp. Fig. 2 | `F/fig_layer_umap_panel.*`, `F/fig_final_layer_rate.*`, `F/fig_layer_rates.*` | ≤ 6 h (UMAPs) |

## Scripts

| Script | What it does | Run by |
|---|---|---|
| `layer_chrom_umap.py` | every layer of one probe model | `01_layers_probe_models.sh` |
| `genos_layer_chrom.py` | every layer of a sharded run | `02_layers_sharded.sh` |
| `plot_layer_umap_panel.py` | layer UMAP panel (earlier draft; not in the current manuscript); writes the per-layer bootstrap caches | `03_figure.sh` |
| `plot_final_layer_rate.py` | Fig. 1c | `03_figure.sh` |
| `plot_layer_rates.py` | Supp. Fig. 2 | `03_figure.sh` |
| `plot_layer_chrom.py` | helpers the panel imports | – |
