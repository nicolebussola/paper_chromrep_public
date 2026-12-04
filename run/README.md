# run/: running the stages

The pipeline is five stage folders (`1_reference_windows/` … `5_layers/`), each with its
step scripts numbered in run order, its Python scripts and a README. This folder holds what
the stages share.

| File | Role |
|---|---|
| `pipeline.sh` | every step of every stage as data: key, step script, tasks, variables, the steps it needs |
| `run_local.sh` | runs a stage's steps in order on one machine; `-n` prints every command instead |
| `common.sh` | sourced by every step: clears `PYTHONPATH`/`PYTHONHOME`, checks the interpreter (`CR_PYTHON`, else `python` on `PATH`), pins thread pools to `CR_THREADS` (else the cores LSF or SLURM granted, else 1), reads every path from `chromrep/paths.py`, and holds the helpers the steps use (`py_gpu`, `py_cpu`, `require`, `run_logged`, the per-configuration arguments) |
| `lib_tables.sh` | task lists and shard counts shared by the steps and `pipeline.sh` |
| `paper_figures.sh` | after stages 3–5: writes every paper figure under its paper name to `outputs/figures/paper/` (Fig1–Fig5, SuppFig1–SuppFig4); assembles Fig. 1 and Fig. 4 from their panels, copies the rest |
| `compose_figure.py` | assembles lettered panels (PNG or PDF) into one figure: `compose_figure.py OUT "a=x.pdf" / "b=y.pdf" "c=z.pdf"` |

```bash
run/run_local.sh -n all            # every command of the pipeline, in dependency order
run/run_local.sh 3                 # stage 3 on this machine (or: chromosome_identity)
run/run_local.sh 2 sharded_merge   # only these steps; a key prefix selects several
bash 2_distorted_queries/05_sharded_embed.sh 12   # one task (MODEL=genos STAGE=base set)
```

A step split into tasks takes the task number as its first argument. On a cluster, run each
command `run_local.sh -n` prints as a job, after the jobs it needs; `examples/lsf/` does
that for LSF. Each stage README gives its steps' time and resources.

Stage order: 1 first; 2 needs 1; 3, 4 and 5 need 1 and 2 and are independent of each other.

## Notes

- **Probe checkpoints are always explicit.** `probe_args` in `common.sh` passes
  `--checkpoint`, `--model-kind`, `--pool` and `--ref` for every probe call, and checks they
  exist: the probes default to the public HyenaDNA, mean pooling.
- **Sharded runs in the probe layout**: `2_distorted_queries/08_sharded_merge.sh` writes each
  sharded configuration's jsons under its configuration name, and fails if one could not be
  written because a file of that name belongs to another run.
- **Scatter queries**: `2_distorted_queries/02_scatter_queries.sh` passes the HyenaDNA probe
  to `scatter_blast.py prep --embedding-json` for query verification.
- **Shard counts** come from `lib_tables.sh`, which both the runs and the merges read, so
  they cannot disagree.
- **TRF window slice**: `build_tandem_repeat_track.py` cuts each window as `[start:end]` on
  the 0-based sequence, one base later than the embeddings and composition
  (`[start-1 : start-1+131072]`). The paper's tandem-repeat features were computed this
  way, so the slice is kept; the effect on a coverage fraction is at most 1/131,072.

## Checking a rerun

Point `CR_OUT` at an empty directory, run the pipeline, then compare its results with the
original ones, number by number:

```bash
python run/compare_results.py <rerun>/results <original results> --report compare.tsv
```

Each `.json`, `.csv`, `.npz`, `.tex` and stdout `.txt` is reported as identical, within
tolerance (`--rtol`, default 1e-6), differs (with its largest differences), dropped-fields
(the shared numbers agree; the original also holds poolings or rows no longer written), or
new-only. A value that is NaN or infinite on one side only differs. The exit status is 1 on any
difference, error, missing output or dropped field; `--allow-dropped` accepts dropped fields. CSV
rows are matched by their text cells, not their position. Any paper output
named in `manifest.csv` that the rerun did not write is reported as missing. Results written
before HyenaDNA-JEPA had one name are found under `jepa` / `jepa_final`. Timing and path
fields, shards, the haplotype cache and the run records are skipped. `--only '<glob>'`
restricts the check to one stage's files.

## Run records and retries

Every step writes a separate JSON record under `results/provenance/` containing
its invocation, Git commit, Python interpreter, installed package versions, and
exported `CR_*` configuration. Retries keep their own records. These records
identify configured input locations. They do not hash datasets or checkpoints.

Patient reports lock the shared CSV during each update and replace it atomically.
Concurrent writers retain each other's model rows, and a retry replaces its own
model/pooling rows. The cluster filesystem must support POSIX file locks.

The scatter threshold figure requires results for all seven configurations and
fails if a configuration is absent or has no scatter conditions.

A fully verified release still requires the reference-window list, published
checkpoint locations, and an environment export from the machine that produced
the paper. The current environment file records the available version evidence.
