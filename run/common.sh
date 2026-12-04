unset PYTHONPATH
unset PYTHONHOME
set -euo pipefail

_cr_die() { echo "common.sh: $*" >&2; exit 2; }

# the step's first argument: which task of an array step (shard, chromosome, model ...)
TASK="${TASK:-${1:-}}"

# ---------------------------------------------------------------- repo root
CR_RUN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CR_REPO="$(cd "${CR_RUN}/.." && pwd)"
[ -f "${CR_REPO}/chromrep/paths.py" ] || _cr_die "repo root not found at '${CR_REPO}' (no chromrep/paths.py)"
# the calling step's own stage folder: its scripts are ${PIPE}/<name>.py
PIPE="$(cd "$(dirname "${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}")" && pwd)"
# shellcheck source=lib_tables.sh
source "${CR_RUN}/lib_tables.sh"

# ---------------------------------------------------------------- interpreter
PY="${CR_PYTHON:-$(command -v python || true)}"
[ -n "${PY}" ] && [ -x "${PY}" ] || _cr_die "no Python interpreter: set CR_PYTHON to the chromrep environment's python"

# ---------------------------------------------------------------- threads: the cores granted, not the host's
NT="${CR_THREADS:-${LSB_DJOB_NUMPROC:-${SLURM_CPUS_PER_TASK:-1}}}"
export OMP_NUM_THREADS="${NT}" OPENBLAS_NUM_THREADS="${NT}" MKL_NUM_THREADS="${NT}"
export NUMBA_NUM_THREADS="${NT}" LOKY_MAX_CPU_COUNT="${NT}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # GPU nodes are offline; every checkpoint is a local dir

py_gpu() { "${PY}" -u -E "$@"; }
py_cpu() { "${PY}" -u "$@"; }

# ---------------------------------------------------------------- every path, from chromrep/paths.py
# Run from the repo root so `import chromrep` resolves through sys.path[0]; -E so a
# re-injected PYTHONPATH cannot shadow it on a GPU node.  Importing chromrep.paths
# also creates the OUT directory tree.
cd "${CR_REPO}"
_cr_paths="$("${PY}" -E -c '
import shlex
from chromrep import paths as P
for k in ("PROJECT", "OUT", "MODELS", "RESULTS", "FIGURES", "BLAST_WORK",
          "HYENA_ZEROSHOT", "CADUCEUS", "NTV3", "GENOS",
          "JEPA_RETRAIN", "JEPA_RETRAIN_TAG"):
    print(f"CR_{k}={shlex.quote(str(getattr(P, k)))}")
')" || _cr_die "could not import chromrep.paths with ${PY}"
eval "${_cr_paths}"
unset _cr_paths
G="${CR_RESULTS}"
mkdir -p "${CR_REPO}/logs" "${G}/stdout"

require() {   # require <path>...: fail before any GPU time is spent on a missing input
  local p
  for p in "$@"; do [ -e "${p}" ] || _cr_die "missing input: ${p}"; done
}

# ---------------------------------------------------------------- per-configuration probe arguments
# probe_args <config> sets:
#   PROBE_ARGS  --checkpoint / --model-kind / --pool / --ref, ALWAYS explicit (and checked to exist).  The
#               probes' defaults are the public HyenaDNA (mean pooling), so a call
#               for any other configuration must pass them.
#   PROBE_SUF   suffix of <probe>_pair_probe<SUF>[_patient].json (what the table scripts read)
#   SCAT_NAME   name in shuffle_scatter_probe_<name>.json (what the scatter figures read)
#   REC_NAME    name in shift_records_3pct_<name>.npz / chord_records/truncation_<name>.npz
probe_args() {
  local kind pool
  case "$1" in
    zeroshot)
      PROBE_SUF=_zeroshot; SCAT_NAME=zeroshot; REC_NAME=hyena_zeroshot_mean
      PROBE_CKPT="${CR_HYENA_ZEROSHOT}"; kind=hyena; pool=mean
      PROBE_REF="${G}/refwin_hyena_zeroshot_full.npz" ;;
    zeroshot_last)
      PROBE_SUF=_zeroshot_lasttoken; SCAT_NAME=zeroshot_last; REC_NAME=hyena_zeroshot_last
      PROBE_CKPT="${CR_HYENA_ZEROSHOT}"; kind=hyena; pool=last
      PROBE_REF="${G}/refwin_hyena_zeroshot_lasttoken_full.npz" ;;
    caduceus)
      PROBE_SUF=_caduceus; SCAT_NAME=caduceus; REC_NAME=caduceus_mean
      PROBE_CKPT="${CR_CADUCEUS}"; kind=masked_lm; pool=mean
      PROBE_REF="${G}/refwin_caduceus_full.npz" ;;
    ntv3)
      PROBE_SUF=_ntv3; SCAT_NAME=ntv3; REC_NAME=ntv3_mean
      PROBE_CKPT="${CR_NTV3}"; kind=masked_lm; pool=mean
      PROBE_REF="${G}/refwin_ntv3_full.npz" ;;
    jepa131k)
      # Not used by the paper's probe stage (the retrain is embedded by the sharded
      # route).  The retrain is a plain HyenaDNA folder, so it loads like the public model.
      PROBE_SUF="_${CR_JEPA_RETRAIN_TAG}"; SCAT_NAME=jepa131k; REC_NAME="${CR_JEPA_RETRAIN_TAG}_mean"
      PROBE_CKPT="${CR_JEPA_RETRAIN}"; kind=hyena; pool=mean
      PROBE_REF="${G}/refwin_${CR_JEPA_RETRAIN_TAG}_full.npz" ;;
    *) _cr_die "probe_args: unknown config '$1' (zeroshot zeroshot_last caduceus ntv3 jepa131k)" ;;
  esac
  PROBE_ARGS=(--checkpoint "${PROBE_CKPT}" --model-kind "${kind}" --pool "${pool}" --ref "${PROBE_REF}")
  require "${PROBE_CKPT}" "${PROBE_REF}"
}

# ---------------------------------------------------------------- sharded models
# sharded_args <genos|genos_eod|jepa131k> sets TAG (run directory under RESULTS), SHARGS
# (sharded_embed.py model flags) and NAME (model name in the patient table).
# genos_eod: Genos with <EOD> (id 12) appended to every input; `last` = the <EOD> state
# (the paper's "Genos last token"), `base` = the final-base state.
# Its tag is `genoseod`, so it never writes into results/genos/, the genos run's.
sharded_args() {
  case "$1" in
    genos)    TAG=genos; NAME=genos; SHARGS=(--model genos) ;;   # checkpoint: CP.GENOS inside sharded_embed.py
    genos_eod) TAG=genoseod; NAME=genos_eod; SHARGS=(--model genos --append-eod) ;;
    jepa131k) TAG="${CR_JEPA_RETRAIN_TAG}"; NAME=jepa131k
              SHARGS=(--model jepa --ckpt "${CR_JEPA_RETRAIN}") ;;
    *) _cr_die "sharded_args: unknown model '$1' (genos genos_eod jepa131k)" ;;
  esac
}
# stage -> sharded_embed.py flag and run-directory suffix
stage_flag() {
  case "$1" in
    base)     STAGEFLAG=();           STAGEDIR="" ;;
    extra)    STAGEFLAG=(--extra);    STAGEDIR=_extra ;;
    s30)      STAGEFLAG=(--stage2);   STAGEDIR=_s30 ;;
    blk)      STAGEFLAG=(--stage3);   STAGEDIR=_blk ;;
    patdist)  STAGEFLAG=(--patdist);  STAGEDIR=_patdist ;;
    patdist2) STAGEFLAG=(--patdist2); STAGEDIR=_patdist2 ;;
    *) _cr_die "stage_flag: unknown stage '$1'" ;;
  esac
}

banner() { echo "=== $* | $(hostname) | $(date) ==="; }

run_logged() {   # run_logged <script> [args...]: run ${PIPE}/<script>.py, stdout also kept under results/stdout/
  local s="$1"; shift
  local tag="${s}${*:+_$(echo "$*" | tr -c 'A-Za-z0-9._-' '_')}"
  banner "${s} $*"
  py_cpu "${PIPE}/${s}.py" "$@" | tee "${G}/stdout/${tag}${CR_SUFFIX:-}.txt"
}

# Keep one record per invocation, including retries and scheduler array tasks.
py_cpu "${CR_RUN}/record_run.py" "${G}" "${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}" "${TASK}" "$@"
