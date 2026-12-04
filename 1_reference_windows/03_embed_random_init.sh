#!/bin/bash
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
EXTRA=()
case "${TASK:?pass the task index as the first argument [1-5]}" in
  1) EMB=hyena_zeroshot; POOL=mean; OUTN=refwin_hyena_randinit1_full;           CK="${CR_HYENA_ZEROSHOT}" ;;
  2) EMB=hyena_zeroshot; POOL=last; OUTN=refwin_hyena_randinit1_lasttoken_full; CK="${CR_HYENA_ZEROSHOT}" ;;
  3) EMB=caduceus;       POOL=mean; OUTN=refwin_caduceus_randinit1_full;        CK="${CR_CADUCEUS}" ;;
  4) EMB=ntv3;           POOL=mean; OUTN=refwin_ntv3_randinit1_full;            CK="${CR_NTV3}" ;;
  # Genos: one pass with <EOD> appended gives both paper configurations (Genos is causal, so the bases' states do
  # not see the <EOD>): the <EOD> state = Genos last token, the mean over the bases = Genos mean pooling.
  # --check-stored first runs the PRETRAINED Genos through this code and stops unless it reproduces both stored files.
  5) EMB=genos;          POOL=eod;  OUTN=refwin_genoseod_randinit1_lasttoken_full; CK="${CR_GENOS}"
     EXTRA=(--out-mean "${G}/refwin_genos_randinit1_full.npz"
            --check-stored "${G}/refwin_genoseod_lasttoken_full.npz" "${G}/refwin_genos_full.npz") ;;
  *) echo "03_embed_random_init: index ${TASK} out of range [1-5]" >&2; exit 2 ;;
esac
SEED=1
require "${CK}"
banner "03_embed_random_init embed reference windows | ${EMB} random init seed ${SEED} ${POOL} -> ${OUTN}.npz"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
py_gpu "${PIPE}/embed_reference_windows.py" --model "${EMB}" --pool "${POOL}" --random-init "${SEED}" \
    --n-windows 0 --out "${G}/${OUTN}.npz" ${EXTRA[@]+"${EXTRA[@]}"}
banner DONE
