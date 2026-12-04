# 1 · Reference windows

The 18,074 GRCh38 reference windows (131,072 bp) that every later stage queries against: their embeddings for HyenaDNA, Caduceus and NTv3, and the composition and repeat features used as baselines. Runs first; needs only the inputs listed in the main README.

```bash
run/run_local.sh 1
```

`G` = the results folder (`$CR_OUT/results`, or `CR_RESULTS`).

## Steps

| Step | What it does | Writes | Time
|---|---|---|---|
| `01_embed_reference.sh` | embeds every window of the window list that has ≤ 2% N | `G/refwin_hyena_zeroshot_full.npz` (also **the window index** every later step reads), `refwin_hyena_zeroshot_lasttoken_full.npz`, `refwin_caduceus_full.npz`, `refwin_ntv3_full.npz` | 2–6 h each
| `02_composition.sh` | GC, 4-mers, soft-masked repeat fraction; repeat families and ages; tandem repeats (TRF); segmental duplications | `G/refwin22_composition.npz`, `G/refwin22_repeat_families.npz`, `data/ml/multichr/allsnp/window_tandem_repeats.npz`, `…/window_tracks_22chr.npz` | a few h  |
| `03_embed_random_init.sh` | the same windows embedded with random weights (the architecture built from its configuration, seed 1, checked to share no parameter tensor with the checkpoint); feeds Supp. Fig. 4. Task 5 first runs the pretrained Genos through the same code and stops unless it reproduces `refwin_genos_full.npz` and `refwin_genoseod_lasttoken_full.npz`. HyenaDNA-JEPA has no task: with random weights it is the same network as random HyenaDNA | `G/refwin_hyena_randinit1_full.npz`, `refwin_hyena_randinit1_lasttoken_full.npz`, `refwin_caduceus_randinit1_full.npz`, `refwin_ntv3_randinit1_full.npz`, `refwin_genos_randinit1_full.npz`, `refwin_genoseod_randinit1_lasttoken_full.npz` | 2–6 h each |

Genos, Genos `<EOD>` and HyenaDNA-JEPA get their reference databases in stage 2, from one pass that also embeds every distorted query (`2_distorted_queries/05_sharded_embed.sh`).

## Scripts

| Script | What it does | Run by |
|---|---|---|
| `embed_reference_windows.py` | one model, every window, mean or last-token pooling; `--random-init SEED` for random weights | `01_embed_reference.sh`, `03_embed_random_init.sh` |
| `build_refwin22_composition.py` | GC, 256 4-mer frequencies, soft-masked repeat fraction | `02_composition.sh` |
| `build_refwin22_repeat_families.py` | share of each window per RepeatMasker family (22 + other) and mean age of 5 families | `02_composition.sh` |
| `build_tandem_repeat_track.py` | TRF tandem-repeat coverage, all arrays and ≥ 95% identical | `02_composition.sh` |
| `build_window_tracks_22chr.py` | segmental-duplication fraction, and the four repeat fractions in one table | `02_composition.sh` |
