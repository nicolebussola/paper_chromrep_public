# 6 · Benchmarks: composition shortcuts

Do published DNA-model benchmark tasks need more than composition? Each task is scored twice on the same positives, with two negative sets:

| Set | Negatives | What it controls |
|---|---|---|
| A | as published | the scores papers report |
| B | sequences on the same chromosome, matched per positive on GC (±0.01), CpG observed/expected (±0.1) and repeat fraction (±0.05), overlapping no positive, no other set B interval and no annotated regulatory DNA: every ENCODE v4 cCRE, every GENCODE v44 transcript start ± 1 kb, and for the histone tasks every released K562 peak file of that mark. Scored on the matched positives only | composition, keeping real, non-regulatory genomic sequence |

NTv3 halves its input several times and doubles it back, so its inputs are centred in `N` padding up to an accepted length; the padding is left out of the pooling. `01_prep.sh` stores a fingerprint of every prepared sequence, its split and set B's matched positives;
`02_embed.sh` skips an output only when it was made from the same fingerprint, and the probe and the report leave out any result made from other sequences.

Each is classified from composition features (GC; GC + CpG; k-mer frequencies up to k = 1…6; + repeat fraction where coordinates exist) and from frozen embeddings.

`01_prep.sh` reports, per task, the share of positives that found a match, the share of published negatives (set A) that overlap annotated regulatory DNA, and the share of positives whose closest composition match would have been annotated regulatory DNA had it not been excluded. Unannotated regulatory elements can still enter set B.

Tasks: the revised Nucleotide Transformer benchmark (`promoter_all`, `enhancers`, `H3K4me3`, `H3K36me3`) and Genomic Benchmarks `human_ocr_ensembl`. Autosomes only.

Download the inputs once, on a machine with internet access (the steps never download):

```bash
setup/fetch_benchmarks.sh          # into ${CR_PROJECT}/data/benchmarks
run/run_local.sh 6                 # or: examples/lsf/submit.sh 6
```

`B` = `$CR_OUT/data/benchmarks`.



## Steps

| Step |  What it does | Writes | Time |
|---|---|---|---|
| `01_prep.sh` |  reads the task, builds negative sets B and C, reports how far each set differs from the positives in GC, CpG and repeat fraction | `B/<task>.npz`, `B/<task>.json` | < 1 h (est.) |
| `02_embed.sh` | embeds the positives and negative sets A and B; HyenaDNA mean and last token, Caduceus, NTv3, Genos | `B/emb/<task>__<configuration>.npz` | ≤ 2 h (est.) |
| `03_probe.sh` |  logistic regression on every feature set and embedding, against every negative set; published train/test split. Also each embedding beside the composition set chosen on the training split (`both:`) and with that set regressed out (`resid:`), with a paired bootstrap of the gain | `G/bench/probe_<task>.json` | hours (est.) |
| `04_report.sh` | every result; shortcut gap (embedding minus the composition set with the best cross-validated AUROC on the training split); the paper's table for sets A and B with 95% intervals: GC, GC + CpG + repeats, the best k-mer set and the best embedding, the k-mer set and the embedding chosen by cross-validated AUROC on the training split; sequence counts and lengths per task | `G/bench/bench_results.csv`, `G/bench/bench_gaps.csv`, `G/bench/bench_tables.csv`, `G/bench/bench_counts.csv`, `G/bench/bench_incremental.csv` | minutes |

## Scripts

| Script | What it does | Run by |
|---|---|---|
| `bench_features.py` | k-mer frequencies, GC, CpG; the dinucleotide shuffle | `bench_data.py`, `bench_probe.py` |
| `bench_data.py` | one task with its three negative sets | `01_prep.sh` |
| `bench_embed.py` | one (task, configuration) | `02_embed.sh` |
| `bench_probe.py` | the probe for one task | `03_probe.sh` |
| `bench_report.py` | the summary tables | `04_report.sh` |
