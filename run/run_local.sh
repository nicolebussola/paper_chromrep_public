#!/bin/bash
# Run a stage's steps one after another on this machine, every task of every step.
#
#   run/run_local.sh [-n] <stage|all> [KEY...]
#     stage  1-5, or reference_windows distorted_queries chromosome_identity distortion layers (or all)
#     KEY    only these steps (a prefix selects several: sharded_embed = every sharded_embed_*)
#     -n     print the commands, run nothing (also a complete recipe to schedule elsewhere)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=pipeline.sh
source "${HERE}/pipeline.sh"

DRY=0
if [ "${1:-}" = "-n" ]; then DRY=1; shift; fi
[ $# -ge 1 ] || { sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
TABLE="$(pipeline_table "$1")"; shift

LOGS="${HERE}/../logs"
[ "${DRY}" = 1 ] || mkdir -p "${LOGS}"
while IFS='|' read -r key step tasks exports _deps _; do
  if [ $# -gt 0 ]; then
    hit=0; for k in "$@"; do case "${key}" in "${k}"*) hit=1 ;; esac; done
    [ "${hit}" = 1 ] || continue
  fi
  if [ -n "${tasks}" ]; then list="$(seq "${tasks%-*}" "${tasks#*-}")"; else list="-"; fi
  for t in ${list}; do
    arg=""; [ "${t}" = - ] || arg=" ${t}"
    cmd="env ${exports:+${exports} }bash ${step}${arg}"
    if [ "${DRY}" = 1 ]; then echo "${cmd}"; continue; fi
    echo "=== ${key}${arg}" >&2
    ( cd "${HERE}/.." && eval "${cmd}" ) 2>&1 | tee "${LOGS}/${key}${arg:+_${t}}.log"
  done
done <<< "${TABLE}"
