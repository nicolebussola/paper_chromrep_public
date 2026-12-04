# 4 · Distortion

Does retrieval of a window survive shifting, truncating and shuffling it? The embedding
results from stage 2 are compared with two baselines run on the exact same query files:
MEGABLAST and 4-mer frequencies. Then: where wrong matches land, which part of a window an
embedding depends on, and the tables and figures.

Needs stages 1 and 2.

```bash
run/run_local.sh 4                 # or: examples/lsf/submit.sh 4
```

## Steps

| Step |  What it does | Writes | Time |
|---|---|---|---|
| `01_blast_prep.sh` | BLAST database of the 18,074 windows; reference distortion query FASTA | `data/blast22/` | ≤ 12 h |
| `02_blast_reference.sh` | MEGABLAST, reference queries | hit tables | ≤ 12 h each |
| `03_blast_reference_summary.sh` | top hit per query | `G/manipulation_blast.json` | minutes |
| `04_blast_scatter.sh` |  MEGABLAST, scattered-shuffle queries | hit tables | ≤ 12 h each |
| `05_blast_scatter_summary.sh` | top hit per query | `G/shuffle_scatter_blast.json` | minutes | 2 cores |
| `06_blast_people_cache.sh` |  the individuals' sequences for the BLAST queries | `data/blast22_patient/hap_chr*.npz` | ≤ 4 h each |
| `07_blast_people_queries.sh` |  the individuals' distortion query FASTA | `data/blast22_patient/` | ≤ 8 h |
| `08_blast_people.sh` |  MEGABLAST, the individuals' queries | hit tables | ≤ 12 h each |
| `09_blast_people_summary.sh` |  top hit per query | `G/manipulation_blast_patient.json` | ~2 h |
| `10_kmer_retrieval.sh` |  4-mer frequency retrieval on the same query files | `G/manipulation_kmer.json`; Table 1's 4-mer column (stdout) | a few h |
| `11_own_next_window.sh` |  at each shift: top match is the own window, the next one, or neither | `G/shift_own_next_neither.json` | minutes |
| `12_position_sensitivity.sh` | p one 4 kb block shuffled at each of 32 positions, 220 windows | `G/position_sensitivity/<model>/` | ≤ 3 h per shard |
| `13_position_summary.sh` |  merges them; position sensitivity figure | `G/position_sensitivity.json`, `F/fig_position_sensitivity.*` | minutes |
| `14_miss_records.sh` |  reruns the reference probes for HyenaDNA, Caduceus, NTv3 keeping every query's top match | `G/miss_records/probe_*` | ≤ 14 h |
| `15_miss_pool.sh` |  pools wrong matches over every configuration–condition pair below 50% top-1 | `G/miss_records_pooled.json` | < 3 h |
| `16_tables.sh` |  self-retrieval; reference and patient distortion tables;  rank of the true window | `G/refwin22_self_retrieval.json`, `G/*manipulation_table*.csv`, `G/distortion_rank_table.csv/.json` | < 1 h |
| `17_figures.sh` |  Fig. 4a (`--panels position`) and 4b (`--pooled 300`); the earlier five-panel, per-condition chord and scattered-bar figures; half-loss thresholds | `F/fig_manipulations_reference*.*`, `F/fig_miss_chords*.*`, `F/fig_scatter_shuffle_bars.*`, `G/shuffle_scatter_thresholds.csv` | ≤ 6 h |
| `18_shuffle_miss_distance.sh` |  Hamming and 4-mer distance of every shuffled query to all 18,074 windows: the genome-wide nearest, and where its own window and each configuration's top match rank | `G/shuffle_miss_distance/<condition>.npz` | < 1 h each (est.) |
| `19_shuffle_miss_summary.sh` |  per configuration and condition: does a window closer than the query's own exist, and is it the one retrieved | `G/shuffle_miss_distance.json` | minutes |
| `20_shuffle_miss_repeats.sh` | repeat fraction and CpG observed/expected of each configuration's wrong top matches; for block shuffles, whether they follow the repeats left intact or those shuffled | `G/shuffle_miss_repeats.json` | < 30 min (est.) |
| `21_shuffle_miss_context.sh` |  the wrong top matches against the query's own window, the 3% of windows closest to it and a typical window, in GC, repeat fraction and 4-mers; how many windows lie within ±0.25 points of each window's GC; how far each shuffle moves a query's 4-mers | `G/shuffle_miss_context.json` | < 1 h (est.) |
| `22_shuffle_miss_percentile.sh` |  Fig. 5: a recovery per shuffle arm and the true match's percentile by Hamming, GC and 4-mers; b each configuration's wrong top match on the same scales (block at start, scattered and block at end as separate columns); c distinct windows hit, % of misses, per shuffle; d where the misses land at the 97% block shuffle, windows in GC order. The text output lists the hub windows and their queries' GC | `G/shuffle_miss_percentile.json`, `F/fig_shuffle_miss_percentile.*` | minutes |
| `23_paper_numbers.sh` | the numbers the Results quote: mismatch counts over shifts and truncations, adjacency and same chromosome vs chance, tested with the source window as the unit (`vs_random_by_window`), and the GC correlation (97% shift left out of those), and the median percentiles of shuffle mismatches | `G/miss_counts_shift_trunc.json`, `G/shuffle_miss_medians.json` | minutes |

`15_miss_pool.sh` waits for `14_miss_records.sh` to *end*, not succeed, so it can report
which records are missing. The paper's pool leaves out the 50% and 97% shifts, where half or
more of the query is the next window: `miss_records.py pool --exclude shift_65536` (the 97%
shift is never pooled).

## Scripts

| Script | What it does | Run by |
|---|---|---|
| `build_refwin_blastdb.py` | BLAST database of the reference windows | `01_blast_prep.sh` |
| `manipulation_blast.py` | reference distortion queries → MEGABLAST per chromosome → summary | `01`–`03` |
| `manipulation_blast_patient.py` | the same for the individuals' queries | `06`–`09` |
| `manipulation_kmer.py` | 4-mer retrieval; `--table` prints Table 1's column | `10_kmer_retrieval.sh` |
| `shift_own_next_neither.py` | own / next / neither window per shift | `11_own_next_window.sh` |
| `position_sensitivity.py` | `run` one shard, `analyze` all | `12`, `13` |
| `miss_records.py` | `export` the sharded runs' top matches, `pool` them | `15_miss_pool.sh` |
| `shuffle_miss_distance.py` | `run` one shuffle condition against every window, `summarize` | `18`, `19` |
| `shuffle_miss_repeats.py` | repeat and CpG content of the shuffle misses | `20` |
| `shuffle_miss_context.py` | how close the shuffle misses are to the query, against the closest 3% and a typical window | `21` |
| `shuffle_miss_percentile.py` | own window and wrong top match as percentiles among all windows (figure) | `22` |
| `refwin22_self_retrieval.py` | undistorted self-retrieval of every configuration | `16_tables.sh` |
| `reference_manipulation_table.py`, `patient_manipulation_table.py` | the distortion CSVs | `16_tables.sh` |
| `distortion_rank_table.py` | rank of the true window  | `16_tables.sh` |
| `plot_manipulations_reference.py` | Fig. 4a (`--panels position`); the five-panel figure | `17_figures.sh` |
| `plot_miss_chords.py` | Fig. 4b (`--pooled 300`); the per-condition figure  | `17_figures.sh` |
| `plot_scatter_shuffle_bars.py` | scattered-shuffle bars  | `17_figures.sh` |
| `miss_counts_shift_trunc.py` | mismatch counts and where they land, shifts and truncations | `23_paper_numbers.sh` |
| `shuffle_miss_medians.py` | median percentile of shuffle mismatches by base order, GC and 4-mers | `23_paper_numbers.sh` |
| `plot_scatter_shuffle.py` | half-loss thresholds of the scattered shuffle | `17_figures.sh` |
