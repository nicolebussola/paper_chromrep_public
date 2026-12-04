#!/bin/bash
# Submit the pipeline to LSF: an example scheduler wrapper around the stage folders.  Each step
# is one bsub (an array for steps with tasks), its resources taken from bsub/<stage>/<step>.bsub,
# and dependencies wired by job ID from run/pipeline.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
# shellcheck source=../../run/pipeline.sh
source "${REPO}/run/pipeline.sh"

# overrides forwarded into every job when set in the submitting shell (see chromrep/paths.py)
FORWARD="CR_PROJECT CR_OUT CR_RESULTS CR_MODELS CR_JEPA_RETRAIN CR_BLASTN CR_MAKEBLASTDB CR_TRF CR_PYTHON CR_SUFFIX"
# CR_LSF_PROJECT replaces the LSF account (#BSUB -P) written in every stage script

_usage() {
  cat <<'USAGE'
examples/lsf/submit.sh [-n] [-l] [-a JOBID]... [-t TASKS] <stage|all> [KEY...]
  stage     1-6, or reference_windows distorted_queries chromosome_identity distortion layers benchmarks, or all
  KEY       step key or prefix (sharded_embed selects every sharded_embed_*); none = the whole stage
  -n        dry run: print the bsub calls and one generated wrapper, submit nothing
  -l        list the keys, arrays and dependencies
  -a JOBID  jobs with no dependency in this call also wait for done(JOBID)
  -t TASKS  only these tasks of every selected array step, e.g. 18 or 3,7-9 (to redo failed shards)
USAGE
  exit "${1:-1}"
}

_wrapper() {   # _wrapper <step script> <exports>: the text piped to bsub
  local script="$1" exports="$2" v kv
  local header="${HERE}/bsub/$(basename "$(dirname "${script}")")/$(basename "${script}" .sh).bsub"
  [ -f "${header}" ] || { echo "no LSF header ${header}" >&2; exit 2; }
  echo "#!/bin/bash"
  if [ -n "${CR_LSF_PROJECT:-}" ]; then
    sed "s/^#BSUB -P .*/#BSUB -P ${CR_LSF_PROJECT}/" "${header}"
  else
    cat "${header}"
  fi
  echo "set -euo pipefail"
  for v in ${FORWARD}; do
    if [ -n "${!v:-}" ]; then echo "export ${v}='${!v}'"; fi
  done
  for kv in ${exports}; do echo "export ${kv}"; done
  echo "[ -f '${script}' ] || { echo 'job script not found: ${script}' >&2; exit 2; }"
  echo "exec bash '${script}' \"\${LSB_JOBINDEX:-}\""   # the array index is the step's task
}

submit_main() {   # submit_main [options] <experiment|all> [KEY...]
  local DRY=0 LIST=0 AFTER="" TASKS="" o OPTIND=1
  while getopts "nla:t:h" o; do
    case "${o}" in
      n) DRY=1 ;; l) LIST=1 ;;
      a) AFTER="${AFTER:+${AFTER} && }done(${OPTARG})" ;;
      t) TASKS="${OPTARG}" ;;
      h) _usage 0 ;; *) _usage ;;
    esac
  done
  shift $((OPTIND - 1))
  [ $# -ge 1 ] || _usage
  local TABLE; TABLE="$(pipeline_table "$1")" || exit 2; shift

  if [ "${LIST}" = 1 ]; then
    printf '%-22s %-38s %-8s %-30s %s\n' KEY SCRIPT ARRAY EXPORTS DEPENDS-ON
    echo "${TABLE}" | while IFS='|' read -r k s a e d _; do
      printf '%-22s %-38s %-8s %-30s %s\n' "${k}" "${s}" "${a:--}" "${e:--}" "${d:--}"
    done
    return 0
  fi

  # selection, kept in table order
  local SELECTED="" k s a e d arg
  while IFS='|' read -r k s a e d _; do
    if [ $# -eq 0 ]; then SELECTED="${SELECTED} ${k}"; continue; fi
    for arg in "$@"; do
      case "${k}" in "${arg}"*) SELECTED="${SELECTED} ${k}"; break ;; esac
    done
  done <<< "${TABLE}"
  [ -n "${SELECTED}" ] || { echo "no job key matches: $*  (-l lists them)" >&2; exit 2; }

  local IDS="" N=0 SHOWN=0 script dep x id name out cond
  _id_of() { local kv; for kv in ${IDS}; do if [ "${kv%%=*}" = "$1" ]; then echo "${kv#*=}"; return 0; fi; done; return 1; }
  _selected() { case " ${SELECTED} " in *" $1 "*) return 0 ;; esac; return 1; }

  # what the jobs will see: every CR_* set here is forwarded; the rest are paths.py defaults
  local v set_here=""
  for v in ${FORWARD} CR_LSF_PROJECT; do
    if [ -n "${!v:-}" ]; then set_here="${set_here}  ${v}=${!v}"$'\n'; fi
  done
  if [ -n "${set_here}" ]; then
    echo "Forwarded into every job:"; printf '%s' "${set_here}"
  else
    echo "No CR_* variable set in this shell: every path is chromrep/paths.py's default."
  fi
  echo "(python -m chromrep.paths prints the resolved paths.)"
  if [ -z "${CR_PYTHON:-}" ]; then
    echo "WARNING: CR_PYTHON is not set, so every job runs the first python on the compute node's PATH." >&2
  fi

  cd "${REPO}"   # the headers' -o/-e paths are relative: logs/ under the repo
  if [ "${DRY}" = 0 ]; then
    command -v bsub >/dev/null 2>&1 || { echo "bsub not found (use -n for a dry run)" >&2; exit 2; }
    mkdir -p logs
  fi
  while IFS='|' read -r k s a e d _; do
    _selected "${k}" || continue
    script="${REPO}/${s}"
    [ -f "${script}" ] || { echo "missing job script ${script}" >&2; exit 2; }
    dep=""
    for x in ${d}; do
      cond=done
      case "${x}" in "~"*) cond=ended; x="${x#\~}" ;; esac
      if id="$(_id_of "${x}")"; then dep="${dep:+${dep} && }${cond}(${id})"
      elif _selected "${x}"; then
        echo "${k} waits for ${x}, which is submitted later in this call: fix the table order" >&2; exit 2
      fi
    done
    if [ -z "${dep}" ] && [ -n "${AFTER}" ]; then dep="${AFTER}"; fi
    if [ -n "${a}" ] && [ -n "${TASKS}" ]; then a="${TASKS}"; fi
    name="cr_${k}${a:+[${a}]}"
    echo "+ bsub -J '${name}'${dep:+ -w '${dep}'} <- ${s}${e:+  [${e}]}"
    if [ "${DRY}" = 1 ]; then
      N=$((N + 1)); id="DRY${N}"
      if [ "${SHOWN}" = 0 ]; then
        echo "  ---- wrapper piped to bsub for ${k} (shown once) ----"
        _wrapper "${script}" "${e}" | sed 's/^/  | /'
        echo "  ----"
        SHOWN=1
      fi
    else
      if [ -n "${dep}" ]; then
        out="$(_wrapper "${script}" "${e}" | bsub -J "${name}" -w "${dep}")"
      else
        out="$(_wrapper "${script}" "${e}" | bsub -J "${name}")"
      fi
      echo "  ${out}"
      id="$(echo "${out}" | sed -n 's/^Job <\([0-9][0-9]*\)>.*/\1/p')"
      [ -n "${id}" ] || { echo "could not read a job ID from bsub's output; stopping (later jobs would lose their dependency)" >&2; exit 3; }
    fi
    IDS="${IDS} ${k}=${id}"
  done <<< "${TABLE}"
  echo "submitted:${IDS}"
}

submit_main "$@"
