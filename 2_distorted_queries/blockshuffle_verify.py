"""Check that the block-shuffle FASTA reproduces the shuffle probe's queries."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

G = CP.RESULTS
CK = CP.HYENA_ZEROSHOT

z = np.load(G / "refwin_hyena_zeroshot_full.npz", allow_pickle=True)
E = z["emb"].astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)
want = json.load(open(G / "shuffle_pair_probe_zeroshot.json"))["arms"]
tok = AutoTokenizer.from_pretrained(CK, trust_remote_code=True)
model = AutoModel.from_pretrained(CK, trust_remote_code=True).eval().cuda()

for arm, N in (("start", 65536), ("end", 65536)):
    recs, name, buf = [], None, []
    for line in open(CP.BLAST_WORK / f"blockshuf_{arm}_{N}.fa"):
        if line.startswith(">"):
            if name:
                recs.append((name, "".join(buf)))
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    recs.append((name, "".join(buf)))
    cos = []
    for name, s in recs:
        i = int(name.split("_")[1])
        ids = tok([s], return_tensors="pt", truncation=True, max_length=160002)["input_ids"].cuda()
        with torch.no_grad():
            h = model(input_ids=ids).last_hidden_state[0].float().mean(0).cpu().numpy()
        cos.append(float(h @ E[i] / np.linalg.norm(h)))
    got, exp = np.array(cos), want[arm][str(N)]["cos_to_original_window"]
    d = abs(got.mean() - exp["mean"])
    se = exp["sd"] / np.sqrt(exp["n"] if "n" in exp else len(got))
    print(
        f"{arm} {N}: n={len(got)} ours {got.mean():.8f} +- {got.std(ddof=1):.8f} | "
        f"probe {exp['mean']:.8f} +- {exp['sd']:.8f} | diff {d:.2e} (one SE {se:.2e})",
        flush=True,
    )
    print("  MATCH: same queries" if d < se / 10 else "  MISMATCH: different draw -- do not use", flush=True)
