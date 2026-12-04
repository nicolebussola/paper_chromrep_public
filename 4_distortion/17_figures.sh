#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
run_logged plot_manipulations_reference
run_logged plot_manipulations_reference --panels position        # Fig. 4a (shift and truncations)
run_logged plot_miss_chords                                       # per-condition chords
run_logged plot_miss_chords --pooled 300                          # Fig. 4b
run_logged plot_scatter_shuffle_bars                              # scattered-shuffle bars
run_logged plot_scatter_shuffle                                   # half-loss thresholds
banner DONE
