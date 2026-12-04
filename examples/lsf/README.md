# Running the pipeline on an LSF cluster

An example of wrapping the stage folders in a scheduler, as used for the paper. Each step becomes
one `bsub` (an array job for steps with tasks, the array index passed as the task),
with its resources from `bsub/<stage>/<step>.bsub` and its dependencies from
`run/pipeline.sh`, wired by job ID.

```bash
examples/lsf/submit.sh -n all              # dry run: every bsub call, nothing submitted
examples/lsf/submit.sh all                 # submit everything in one call
examples/lsf/submit.sh 4                   # one stage (assumes the stages it needs have finished)
examples/lsf/submit.sh 2 sharded_merge         # a subset; a key prefix selects several steps
examples/lsf/submit.sh -a 271234567 4     # also wait for a job that is still running
examples/lsf/submit.sh -l 3               # keys, task ranges and dependencies
```

LSF does not pass the submitting shell's environment to jobs here, so `submit.sh` writes
every `CR_*` variable set in your shell into each job, and prints the ones it forwards.
Set `CR_PYTHON` (and the paths: see the main README) before submitting.

What is specific to the cluster the paper ran on, and has to be adapted elsewhere:
- the account (`#BSUB -P`): set `CR_LSF_PROJECT` and the submitter replaces it;
- the queues (`premium`, `gpuexpress`, `gpu`) and the GPU resource (`-R h100nvl`) in
  `bsub/*/*.bsub`;
- memory (`rusage[mem=...]`) is in MB per core there; some clusters count it per job.

For another scheduler (SLURM, PBS ...), `run/run_local.sh -n all` prints every command
in dependency order, and each stage's README gives its steps' resources.
