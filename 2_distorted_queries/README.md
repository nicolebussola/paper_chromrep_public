# 2 · Distorted queries

Every query the experiments score, for all seven configurations: 2,200 reference windows
(100 per autosome) shifted, truncated and shuffled, and the same windows in five personal haplotypes. The models are embedded by one of two routes:

- **Probes** (HyenaDNA mean and last token, Caduceus, NTv3): each probe builds the distorted
  queries, embeds them and scores them against the stage-1 databases on the fly.
- **Sharded runs** (Genos, Genos with `<EOD>` appended, HyenaDNA-JEPA): one GPU pass, split
  into shards, embeds the 18,074 reference windows, every distorted query and the people,
  keeping every layer; the merge writes their reference databases and their results.

![The sequence distortion pipeline (paper Fig. 3)](distortion_pipeline.png)

*The sequence distortion pipeline.*

Needs stage 1.

```bash
run/run_local.sh 2                 # or: examples/lsf/submit.sh 2
```

## Steps

| Step | What it does | Writes | Time |
|---|---|---|---|
| `01_probes.sh` | probes for HyenaDNA, Caduceus, NTv3 | `G/{shift,truncation,shuffle}_pair_probe_<m>[_patient].json`, `shuffle_scatter_probe_<m>.json`, `person_retrieval_control_<m>.json`, `shift_records_3pct_*.npz`, `chord_records/` | reference ~8 h, people 30–60 h per job |
| `02_scatter_queries.sh` | FASTA of the scattered-shuffle queries, the exact ones the probe scored | `data/blast22/scatter_q*.fa` | ≤ 6 h |
| `03_blockshuffle_queries.sh` | FASTA of the block-shuffle queries; fails unless they match the probe's | `data/blast22/blockshuf_*.fa` | ~2 h |
| `04_haplotype_cache.sh` | keeps the five people's haplotype 1 at the query windows and the next window | `G/hapcache/chr*.npz` | minutes each |
| `05_sharded_embed.sh` | the sharded pass: reference windows, distortions, people undistorted | `G/<tag>{,_extra,_s30,_blk}/shard*.npz` | ≤ 6 h per shard (Genos ~3.3 s per window) |
| `06_sharded_people.sh` | the people's shifted and truncated windows | `G/<tag>_patdist{,2}/shard*.npz` | ≤ 6 h per shard |
| `07_people_embed.sh` | the people's undistorted windows, which the probes never saved | `G/<m>_patient/shard*.npz` | ≤ 6 h per shard |
| `08_sharded_merge.sh` | merges the shards; reference databases, retrieval reports, probe-layout jsons, patient tables | `G/refwin_genos_full.npz`, `refwin_genoseod{,_lasttoken}_full.npz`, `refwin_jepa131k_s4000_all_full.npz`, `sharded_retrieval_<tag>.json`, `chord_records/<tag>_*.npz`, `sharded_patient_<tag>_*.json`, patient CSVs | a few h |
| `09_sharded_tables.sh` | the sharded rows of the reference distortion table; merges `07_people_embed` | `G/reference_manipulation_table_sharded.csv`, `G/<m>_patient/patient_*.npz` | < 1 h |
| `10_haplotype2_cache.sh` | as `04`, for the five people's haplotype 2 | `G/hapcache_hap2/chr*.npz` | minutes each |
| `11_haplotype2_embed.sh` | the people's undistorted haplotype 2, for the five models that cover the seven configurations | `G/<tag>_patient_hap2/shard*.npz` | ≤ 6 h per shard (Genos ~1 h) |
| `12_haplotype2_report.sh` | merges `11`; a person's two haplotypes vs another person's vs another window, per configuration | `G/<tag>_patient_hap2/patient_hap2_*.npz`, `G/hap_pair_distance.json` | minutes |

Tags: `genos`, `genoseod` (Genos with `<EOD>`), `jepa131k_s4000_all` (HyenaDNA-JEPA).

The people's sequences are their haplotype 1, the first copy of each phased genome; `10`–`12` embed haplotype 2 (`sharded_embed.py --patient --hap 2`) to check that the choice does not matter.

### Genos with `<EOD>` appended

The paper's "Genos last token" is the hidden state at Genos's end-of-document token `<EOD>`
(id 12), appended to every input (`sharded_embed.py --append-eod`). One pass keeps, per
layer, `last` = the `<EOD>` state and `mean` over every position except `<EOD>` (= the genos
run's mean, the database for `4_distortion/12_position_sensitivity.sh`). Its merge fails
(exit 4) unless the mean vectors reproduce the genos run's at cosine ≥ 0.99, so it waits for
the genos merge. Only these poolings are written; `chromrep/configs.py` (`SHARDED_POOLS`)
lists them for each run.

| Stage | Items | Shards | GPU-h | Per shard |
|---|---|---|---|---|
| base: 18,074 windows + shift 3/12.5%, truncations, scatter 1/3/10% + 5 people undistorted | 46,674 | 30 | ~38 | ~1.3 h |
| extra: shift 50/97%, larger truncations, shift-0 control | 15,500 | 25 | ~8 | ~0.3 h |
| s30: 30% scatter | 2,200 | 10 | ~2 | ~0.2 h |
| blk: 8 block shuffles | 17,600 | 25 | ~16 | ~0.7 h |
| patdist: people, 4 shifts + 8 truncations | 132,000 | 40 | ~41 | ~1.0 h |
| patdist2: people, the 114,688 bp pair | 22,000 | 40 | ~10 | ~0.3 h |

The Genos run has the same items and shards.

## Scripts

| Script | What it does | Run by |
|---|---|---|
| `shift_pair_probe.py` | shifted queries; also the people's haplotype reader shared by other scripts | `01_probes.sh`, `4_distortion/14_miss_records.sh` |
| `truncation_pair_probe.py` | truncated queries | same |
| `shuffle_pair_probe.py` | block-shuffled and scattered-shuffle queries | same |
| `person_retrieval_control.py` | undistorted retrieval from the people's haplotypes | `01_probes.sh` |
| `scatter_blast.py` | scattered-shuffle query FASTA (`prep`), and MEGABLAST on it | `02_scatter_queries.sh`, `4_distortion/04–05` |
| `blockshuffle_queries.py`, `blockshuffle_verify.py` | block-shuffle query FASTA, and the check that it matches the probe | `03_blockshuffle_queries.sh` |
| `sharded_embed.py` | the sharded pass (`run`), merge (`merge`), haplotype cache (`cache`) | `04`–`09` |
| `sharded_retrieval_report.py` | retrieval at every layer from a merged run | `08_sharded_merge.sh` |
| `sharded_patient_report.py` | patient shift and truncation scores from a merged run | `08_sharded_merge.sh` |
| `sharded_to_probe_json.py` | a merged run's results in the probes' json layout, for the figures | `08_sharded_merge.sh` |
| `self_retrieval_check.py` | undistorted self-retrieval margins of a merged run | `08_sharded_merge.sh` |
| `sharded_to_manip_csv.py` | the sharded rows of the reference distortion table | `09_sharded_tables.sh` |
| `hap_pair_distance.py` | does the choice of haplotype matter? cosine distances and re-identification | `12_haplotype2_report.sh` |
