# Genomic language models fail to localize sequences at chromosome resolution

Code to reproduce every figure, table and quoted number in

> **Core properties of the human genome are not encoded in genomic foundation models.**


Genomic foundation models (GFMs) are artificial intelligence models trained on genome sequences. GFMs are intended to provide a digital representation of the human genome that can be used to perform a wide range of medical and scientific tasks. Such tasks require knowledge of basic properties of the genome (e.g., where in the genome a sequence lies), yet GFMs are never taught these properties. As foundation models can acquire abilities beyond the task on which they are trained, whether GFMs have nonetheless learned these properties remains an open question. The study reported here examines whether the digital representation that a GFM returns for a sequence (i.e., its "embedding") encodes which chromosome the sequence comes from. Chromosome identity could be predicted from sequence composition alone (e.g., the relative frequencies of the four DNA bases), and GFM embeddings provided no predictive value beyond this compositional information. Embeddings also did not encode where within a chromosome a sequence lies. When a sequence was shifted, shortened or shuffled, traditional sequence alignment tools still identified its original location, whereas its embedding matched a sequence that was similar in composition but rarely nearby in the genome or on the same chromosome. On five widely used benchmark tasks that detect functional elements (e.g., promoters, enhancers), GFM embeddings offered little advantage over sequence composition alone. Finally, GFMs with the same architecture but random, never-trained weights encoded sequence composition as accurately as trained GFMs. Together, these findings indicate that the predictive value of GFM embeddings can be accounted for by sequence composition, and provide little evidence that GFMs have learned core properties of the human genome.

## Contents


- [Genomic language models fail to localize sequences at chromosome resolution](#genomic-language-models-fail-to-localize-sequences-at-chromosome-resolution)
  - [Contents](#contents)
  - [Repository layout](#repository-layout)
  - [Requirements](#requirements)
  - [Inputs and setup](#inputs-and-setup)
  - [The seven configurations](#the-seven-configurations)
  - [Running the pipeline](#running-the-pipeline)
  - [Checking a run](#checking-a-run)
    - [Running a script by hand](#running-a-script-by-hand)
  - [Where each figure and table comes from](#where-each-figure-and-table-comes-from)
    - [Quoted numbers: `manifest.csv`](#quoted-numbers-manifestcsv)
  - [Data availability](#data-availability)
  - [License](#license)
  - [Citation](#citation)


## Repository layout

```
1_reference_windows/   stage 1: reference embeddings, composition and repeat features
2_distorted_queries/   stage 2: probes and sharded runs, every distorted query
3_chromosome_identity/ stage 3: Figs 1a-b, 2; Supp. Figs 1, 3, 4
4_distortion/          stage 4: Figs 3-5, Table 1, the mismatch and shuffle numbers
5_layers/              stage 5: Fig. 1c, Supp. Fig. 2
6_benchmarks/          stage 6: benchmark tasks against composition (Table 2)
                       (each: README.md, NN_<step>.sh in run order, the Python scripts)
run/                   pipeline.sh (every step, its tasks and needs), run_local.sh, common.sh;
                       paper_figures.sh + compose_figure.py assemble the paper's figures
chromrep/              paths.py (every path, env-overridable), configs.py (the seven
                       configurations); importing it puts every stage folder on sys.path
examples/lsf/          the LSF submitter and per-step resource headers the paper used
setup/patch_caduceus.py      applies the two Caduceus source patches
setup/fetch_benchmarks.sh    downloads the stage 6 benchmark tasks and regulatory annotations
training/jepa131k_params.json   the settings HyenaDNA-JEPA was trained with
tests/                 pytest suite
manifest.csv           every figure, table and quoted number → script, file, key
environment.yml        the Python environment
```

## Requirements

**Hardware.** The paper was run on an LSF cluster, with every GPU job on a single NVIDIA
H100 NVL (94 GB) or A100. Classifier, nearest-neighbour and BLAST jobs ran on CPU nodes
with up to 16 cores. The largest CPU step, merging the sharded Genos embeddings, needs
80 GB of RAM. Roughly:

| Part | Cost |
|---|---|
| Distortion probes, people's side (`2_distorted_queries/01_probes.sh`) | most of the GPU time, ~0.6–1k GPU-h |
| Genos, and Genos with `<EOD>` (`2_distorted_queries/05`–`08`) | ~115 GPU-h each |
| Logistic-regression classifiers (`3_chromosome_identity/01_classifiers.sh`) | up to a day on 16 cores per configuration |
| Benchmark embeddings and probe (`6_benchmarks/02_embed.sh`, `03_probe.sh`) | ≤ 2 GPU-h per task and model; the probe needs 128 GB per task |

Each stage's README gives the time and resources of every step.

**Python environment.**

```bash
conda env create -f environment.yml
conda activate chromrep
```

Keep NumPy at 1.26.4: NumPy 2 breaks `accelerate` 1.4.0.

**Caduceus** needs two more steps.

1. Install the `mamba_ssm` and `causal_conv1d` wheels built for torch 2.6 / CUDA 12 /
   Python 3.11. Use `--no-deps`, so pip cannot upgrade NumPy or torch:
   `causal_conv1d-1.5.0.post8+cu12torch2.6cxx11abiFALSE-cp311` and
   `mamba_ssm-2.2.4+cu12torch2.6cxx11abiFALSE-cp311`.
2. Apply two source patches:

   ```bash
   python setup/patch_caduceus.py "$CR_PROJECT/checkpoints/caduceus_ps_131k_local"
   ```

   - `tie_weights(self)` becomes `tie_weights(self, *args, **kwargs)` in
     `modeling_caduceus.py`, because recent transformers pass it arguments.
   - In `mamba_ssm/utils/generation.py`, two output classes that transformers has
     removed fall back to placeholders, so that `mamba_ssm` imports. Caduceus never
     uses that code.

   The script can be run more than once, keeps each original as `<file>.orig`, and
   takes `--dry-run`. In the environment that produced the paper, it reports both files
   as already patched.

`mamba_ssm` imports only where there is a GPU driver, so Caduceus runs only on a GPU node.

**External tools.**
- BLAST+ 2.16.0 (`blastn`, `makeblastdb`): the MEGABLAST baseline
- Tandem Repeats Finder 4.10.0-rc2: tandem-repeat features
- LSF, to submit the job scripts

## Inputs and setup

Raw inputs are read from `CR_PROJECT`; every output is written under `CR_OUT`.

```
$CR_PROJECT/
  fasta/chr1.fa … chr22.fa                    GRCh38 (UCSC hg38, soft-masked)
  data/annotation/rmsk.txt.gz                 UCSC hg38 RepeatMasker table
  data/genomicSuperDups_hg38.txt.gz           UCSC hg38 segmental duplications
  data/ml/multichr/allsnp/chunk_windows_22chrom.npz   the reference window list
  haplotype_sequences_all/                    TOPMed haplotypes
  checkpoints/caduceus_ps_131k_local/         Caduceus-PS patched (see Requirements)
  data/benchmarks/                            stage 6 tasks and annotations: setup/fetch_benchmarks.sh
$CR_MODELS/
  hyenadna-medium-160k-seqlen-hf/   NTv3_100M_pre/   genos-1.2b/
  hyenadna-jepa-131k/               HyenaDNA-JEPA
```

| Variable | Meaning | Default |
|---|---|---|
| `CR_PROJECT` | root holding the raw inputs | the repo's parent directory |
| `CR_OUT` | output root: `results/`, `figures/`, `data/` | `<repo>/outputs/` |
| `CR_RESULTS` | the results folder, if it is not `$CR_OUT/results` | `$CR_OUT/results` |
| `CR_MODELS` | model checkpoints | `$CR_PROJECT/..` |
| `CR_JEPA_RETRAIN` | the HyenaDNA-JEPA folder | `$CR_MODELS/hyenadna-jepa-131k` |
| `CR_BLASTN`, `CR_MAKEBLASTDB`, `CR_TRF` | external binaries | `blastn`, `makeblastdb`, `trf` on `PATH` |
| `CR_PYTHON` | interpreter every step uses | the first `python` on `PATH` |
| `CR_THREADS` | threads per step | the cores the scheduler granted, else 1 |
| `CR_SUFFIX` | appended to every table, figure and intermediate the downstream stages write | empty |

Check the resolved paths before running anything:

```bash
python -m chromrep.paths
```

`run/common.sh` applies all of this, so these rules only matter when you run a
pipeline script by hand.

**Set the paths first.** Every step reads its paths from `CR_*` variables; anything not
set falls back to the defaults in `chromrep/paths.py`: inputs in the repo's parent folder,
models one level above that, outputs in `outputs/`, tools on `PATH`. Otherwise set at least:

```bash
export CR_PROJECT=/path/to/inputs      # fasta/, data/, haplotype_sequences_all/
export CR_MODELS=/path/to/models       # the model checkpoint folders
export CR_OUT=/path/to/outputs
export CR_PYTHON=/path/to/envs/chromrep/bin/python
export CR_TRF=/path/to/trf
```

## The seven configurations

| Key | Model | Read-out |
|---|---|---|
| `zeroshot` | HyenaDNA-medium-160k (public checkpoint) | mean pooling |
| `zeroshot_last` | HyenaDNA-medium-160k | last token |
| `jepa131k` | HyenaDNA-JEPA: the public HyenaDNA backbone retrained with the JEPA-DNA objective at 131 kb, target encoder at step 4,000 (run tag `jepa131k_s4000_all`) | mean pooling |
| `caduceus` | Caduceus-PS-131k | mean pooling |
| `ntv3` | NTv3-100M | mean pooling |
| `genos` | Genos-1.2B | mean pooling |
| `genos_eod` | Genos-1.2B | last token, read at an appended `<EOD>` token (sharded tag `genoseod`) |

**HyenaDNA-JEPA is used as released, not retrained.**  The released weights are the target encoder at step 4,000, saved
as an ordinary Hugging Face HyenaDNA folder: it loads with
`AutoModel.from_pretrained(<folder>, trust_remote_code=True)`, like the public model.
`training/jepa131k_params.json` records the training settings.

## Running the pipeline

The pipeline is six stages, one folder each.

| Stage | What it computes
|---|---
| [`1_reference_windows/`](1_reference_windows/) | the 18,074 reference windows: embeddings (HyenaDNA, Caduceus, NTv3, Genos; pretrained and with random weights), composition and repeat features |
| [`2_distorted_queries/`](2_distorted_queries/) | every distorted query and the five personal genomes, for all seven configurations: probes (HyenaDNA, Caduceus, NTv3) and sharded runs (Genos, Genos `<EOD>`, HyenaDNA-JEPA) |
| [`3_chromosome_identity/`](3_chromosome_identity/) | classifiers naming the chromosome, chromosome centroids vs GC, untrained models | Figs 1a–b, 2; Supp. Figs 1, 3, 4 |
| [`4_distortion/`](4_distortion/) | MEGABLAST and 4-mer baselines, own/next window, position sensitivity, where wrong matches land, tables and figures | Figs 3–5, Table 1 |
| [`5_layers/`](5_layers/) | chromosome identity at every layer | Fig. 1c, Supp. Fig. 2 |
| [`6_benchmarks/`](6_benchmarks/) | five published benchmark tasks scored against their published negatives and against composition-matched genomic sequences, from composition features and embeddings | Table 2 |

 `run/pipeline.sh` lists every step with its tasks and the steps
it needs; [`run/README.md`](run/README.md) explains the shared machinery.



**Run.**

```bash
run/run_local.sh -n all            # every command of the pipeline, in dependency order
run/run_local.sh 3                 # one stage on this machine
bash 2_distorted_queries/05_sharded_embed.sh 12   # one task of one step (MODEL=genos STAGE=base set)
```

A step split into tasks (shards, chromosomes, models) takes the task number as its first
argument. `run_local.sh` runs every task one after another, which is practical for the CPU
steps; the GPU work (~1,000 GPU-hours) needs a cluster. On a cluster, run each command
`run_local.sh -n` prints as a job, after the jobs it needs. [`examples/lsf/`](examples/lsf/)
does that for LSF (`examples/lsf/submit.sh all`) and is the setup the paper used.

## Checking a run

```bash
python -m pytest tests -q      # static checks, path resolution, --help of every script, the manifest
```


Several stages check themselves at run time:
- every database comparison first asserts that the `(chromosome, window start)` arrays
  are identical;
- `2_distorted_queries/03_blockshuffle_queries.sh` fails unless the block-shuffled FASTA reproduces the probe's queries;
- the Genos `<EOD>` merge fails unless its mean vectors reproduce the Genos run at
  cosine ≥ 0.99.


### Running a script by hand

The job scripts take care of the following.

- **Pass the checkpoint explicitly to the probes.** `shift_pair_probe.py`,
  `truncation_pair_probe.py`, `shuffle_pair_probe.py` and `person_retrieval_control.py`
  default to HyenaDNA with mean pooling; `probe_args` in `run/common.sh` gives the
  arguments for each configuration.
- **Some scripts have no argument parser**, so `--help` runs them instead of printing
  usage. They are:
  - the builders (`build_*`);
  - `blockshuffle_queries.py`, `blockshuffle_verify.py`;
  - `distortion_rank_table.py`;
  - `plot_scatter_shuffle.py`.

  Read the docstring at the top of each instead.
- **Delete the layer-panel caches before re-plotting.** `plot_layer_umap_panel.py`
  reuses `layer_chrom_*_boot.json` and `layer_umap_coords.npz` without checking them
  against their inputs. `5_layers/03_figure.sh` deletes them first.
- **Scatter preparation verifies regenerated queries against the HyenaDNA probe.**
  `2_distorted_queries/02_scatter_queries.sh` passes its JSON through `--embedding-json`.

## Where each figure and table comes from

Figure numbers follow the current manuscript (six-section Results: chromosome, genomic position, base order,
benchmarks, untrained models). After stages 3–5, `bash run/paper_figures.sh` writes every figure under its paper name
to `outputs/figures/paper/` (Fig. 1 and Fig. 4 are assembled from their panels by `run/compose_figure.py`).

| Paper object | Script | Made by |
|---|---|---|
| Fig. 1a Participant chromosome embeddings (UMAP) | `plot_patient_chrom_umap.py --subset 0.9 --size 5` | `3_chromosome_identity/04_figures.sh` |
| Fig. 1b Distance from chromosome 4 vs GC | `plot_chrom_centroid_gc_dotplot.py` | `3_chromosome_identity/04_figures.sh` |
| Fig. 1c Same-chromosome rate, final layer | `layer_chrom_umap.py`, `genos_layer_chrom.py` → `plot_final_layer_rate.py` | `5_layers/03_figure.sh` |
| Fig. 2 Chromosome classifiers, logistic regression (a curves, b confusion matrices) | `refwin22_chrom_resolution.py` → `plot_refwin22_chrom_figure.py --clf lr --families --order gc --ks 1 8 all`; error-pattern correlations `confusion_gc_locality.py` | `3_chromosome_identity/04_figures.sh` |
| Fig. 3 Sequence distortion pipeline | drawn schematic, `2_distorted_queries/distortion_pipeline.png` | `run/paper_figures.sh` (copied) |
| Fig. 4a Recovery under shift and truncation | probes, `sharded_embed.py`, `manipulation_blast.py`, `manipulation_kmer.py`, `shift_own_next_neither.py` → `plot_manipulations_reference.py --panels position` | `4_distortion/17_figures.sh` |
| Fig. 4b Where mismatches land (300 pooled per configuration) | `miss_records.py` → `plot_miss_chords.py --pooled 300` | `4_distortion/17_figures.sh` |
| Fig. 5 Shuffled sequences (a recovery and true match, b embedding match, c distinct matches, d ring) | `shuffle_miss_distance.py` → `shuffle_miss_percentile.py` | `4_distortion/22_shuffle_miss_percentile.sh` |
| Table 1 Recovery rates in the participants' genomes | `patient_manipulation_table.py`, `sharded_patient_report.py`, `manipulation_blast_patient.py`, `shift_own_next_neither.py`; 4-mer column `manipulation_kmer.py --table` | `4_distortion/16_tables.sh`; 4-mer column `4_distortion/10_kmer_retrieval.sh` |
| Table 2 Benchmark AUROC, sets A and B | `bench_data.py`, `bench_embed.py`, `bench_probe.py` → `bench_report.py` | `6_benchmarks/04_report.sh` |
| Methods table: benchmark sequence counts | `bench_data.py` → `bench_report.py` | `6_benchmarks/04_report.sh` |
| Supp. Fig. 1 Robustness of the chromosome-GC correlation | `chrom_centroid_robustness.py` | `3_chromosome_identity/04_figures.sh` |
| Supp. Fig. 2 Same-chromosome rate at every layer | `layer_chrom_umap.py`, `genos_layer_chrom.py` → `plot_layer_rates.py` | `5_layers/03_figure.sh` |
| Supp. Fig. 3 Chromosome classifiers, random forest and XGBoost | `plot_refwin22_chrom_curves.py` | `3_chromosome_identity/04_figures.sh` |
| Supp. Fig. 4 GC in trained and untrained embeddings; GC $R^2$ with random weights | `embed_reference_windows.py --random-init 1` → `random_init_chrom.py` | `1_reference_windows/03_embed_random_init.sh` → `3_chromosome_identity/05_random_init.sh` |
| Mismatch counts, adjacency, chromosome and GC numbers (genomic position section) | `miss_counts_shift_trunc.py` | `4_distortion/23_paper_numbers.sh` |
| Median percentiles of shuffle mismatches (base order section) | `shuffle_miss_medians.py` | `4_distortion/23_paper_numbers.sh` |

**Additional plots**: the five-panel retrieval
figure (`plot_manipulations_reference.py` without `--panels`), the per-condition chord figure (`plot_miss_chords.py` without `--pooled`), the scattered-shuffle bars (`plot_scatter_shuffle_bars.py`), the layer UMAP panel (`plot_layer_umap_panel.py`), position sensitivity (`position_sensitivity.py`), raw vs normalised ordering (`chrom_order_raw_vs_norm.py`), the rank of the true window (`distortion_rank_table.py`) and the pooled-miss summary over shuffles (`miss_records.py pool`).

### Quoted numbers: `manifest.csv`

Every figure, table and number quoted in the text has one row in `manifest.csv`.





## Data availability

> GRCh38 (hg38) sequence and the RepeatMasker (`rmsk`) and segmental duplication
> (`genomicSuperDups`) tables are available from the UCSC Genome Browser
> (https://hgdownload.soe.ucsc.edu/goldenPath/hg38/).
>
> The pretrained models are available
> from their authors: HyenaDNA-medium-160k, Caduceus-PS-131k, NTv3-100M and Genos-1.2B.
>
> The HyenaDNA-JEPA checkpoint evaluated in the paper
> (target encoder, step 4,000) is available upon request.
>
> The personal genome data are available as TOPMed data, through controlled access
> in dbGaP.
>
> The benchmark tasks are the revised Nucleotide Transformer downstream tasks
> (https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised)
> and Genomic Benchmarks `human_ocr_ensembl`
> (https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks). The regulatory annotations excluded from the matched background are the ENCODE v4 candidate cis-regulatory elements
> (ENCFF420VPZ), GENCODE release 44 and the released ENCODE K562 H3K4me3 and H3K36me3 peaks
> (https://www.encodeproject.org); `setup/fetch_benchmarks.sh` downloads all of them.



## License

The code is released under the MIT license (`LICENSE`). It does not cover the model checkpoints, which keep their own licenses; HyenaDNA-JEPA is a fine-tune of HyenaDNA-medium-160k and follows its terms.


## Citation

```bibtex
@article{Bussolaglm2026,
  title   = {Core properties of the human genome are not encoded in genomic foundation models},
  author  = {Bussola N. and O'Connell S., Lee S., Hoang D. T., Wirth M., Shavit Y., Daniel N., Nayshool O., Leib G., Zinger T., Ofer D., Kellerman R., Dominissini D., Rechavi G., Beckmann N.and Charney A. W.},
  journal = {In preparation},
  year    = {In preparation},
  doi     = {In preparation}
}
```
