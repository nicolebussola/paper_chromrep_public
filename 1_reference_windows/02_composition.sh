#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
require "${G}/refwin_hyena_zeroshot_full.npz"
for s in build_refwin22_composition build_refwin22_repeat_families \
         build_tandem_repeat_track build_window_tracks_22chr; do
  banner "02_composition ${s}"
  py_cpu "${PIPE}/${s}.py"
done
banner DONE
