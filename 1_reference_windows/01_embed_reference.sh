#!/bin/bash

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/common.sh" || exit 2
case "${TASK:?pass the task index as the first argument [1-4]}" in
  1) EMB=hyena_zeroshot; POOL=mean; OUTN=refwin_hyena_zeroshot_full;           CK="${CR_HYENA_ZEROSHOT}" ;;
  2) EMB=hyena_zeroshot; POOL=last; OUTN=refwin_hyena_zeroshot_lasttoken_full; CK="${CR_HYENA_ZEROSHOT}" ;;
  3) EMB=caduceus;       POOL=mean; OUTN=refwin_caduceus_full;                 CK="${CR_CADUCEUS}" ;;
  4) EMB=ntv3;           POOL=mean; OUTN=refwin_ntv3_full;                     CK="${CR_NTV3}" ;;
  *) echo "01_embed_reference: index ${TASK} out of range [1-4]" >&2; exit 2 ;;
esac
require "${CK}"
banner "01_embed_reference embed reference windows | ${EMB} ${POOL} -> ${OUTN}.npz"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
py_gpu "${PIPE}/embed_reference_windows.py" --model "${EMB}" --pool "${POOL}" \
    --n-windows 0 --out "${G}/${OUTN}.npz"
banner DONE
