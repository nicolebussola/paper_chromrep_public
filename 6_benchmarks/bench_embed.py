"""Embed every sequence of one prepared benchmark task with one configuration."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import time

import numpy as np
from bench_data import TASKS  # noqa: E402
from embed_reference_windows import embed, load_model  # noqa: E402  stage 1, on sys.path once chromrep is imported

from chromrep import paths as CP

BENCH = CP.BENCH
SETS = ("pos", "A", "B")
# configuration -> (model, pool)
CONFIGS = {
    "hyena_mean": ("hyena_zeroshot", "mean"),
    "hyena_last": ("hyena_zeroshot", "last"),
    "caduceus": ("caduceus", "mean"),
    "ntv3": ("ntv3", "mean"),
    "genos": ("genos", "mean"),
}
BATCH = {"genos": 16}
JOBS = [(t, c) for t in TASKS for c in CONFIGS]


def length_multiple(model, tok):
    """(input-length multiple NTv3 needs, special tokens added); 2**down-sampling stages, else 128."""
    cfg = model.config.to_dict()
    n = [v for k, v in cfg.items() if "downsampl" in k.lower() and isinstance(v, int) and 0 < v < 16]
    mult = 2 ** n[0] if n else 128
    extra = len(tok("A" * mult)["input_ids"]) - mult
    return mult, extra


def pad_n(seqs, mult, extra):
    """Each sequence centred in N padding so that its token count (with special tokens) is a multiple of mult."""
    L = len(seqs[0])
    T = -(-(L + extra) // mult) * mult - extra
    left = (T - L) // 2
    return ["N" * left + q + "N" * (T - L - left) for q in seqs]


def emb_path(task, cfg):
    return BENCH / "emb" / f"{task}__{cfg}.npz"


def run(task, cfg):
    model_name, pool = CONFIGS[cfg]
    dest = emb_path(task, cfg)
    z = np.load(BENCH / f"{task}.npz", allow_pickle=True)
    if dest.exists():
        with np.load(dest) as old:
            if "inputs" in old and str(old["inputs"]) == str(z["inputs"]):
                print(f"{dest.name} exists for these inputs, skipped")
                return
        print(f"{dest.name} was made from other inputs, redone", flush=True)
    seqs = {s: list(z[f"{s}_seq"]) for s in SETS}
    flat = [q for s in SETS for q in seqs[s]]
    print(f"{task} | {cfg}: {len(flat):,} sequences ({', '.join(f'{s} {len(seqs[s]):,}' for s in SETS)})", flush=True)
    model, tok = load_model(model_name)
    pad = None
    if model_name == "ntv3":  # a U-Net: lengths must survive every halving, so pad with N and pool the real bases
        mult, extra = length_multiple(model, tok)
        pad = (mult, extra, tok.convert_tokens_to_ids("N"))
        print(f"  ntv3: inputs padded with N to a multiple of {mult} tokens ({extra} special tokens)", flush=True)
    E = None
    lens = np.array([len(q) for q in flat])
    bs = BATCH.get(model_name, 64)
    t0, done = time.time(), 0
    for L in np.unique(lens):  # equal lengths per batch: no padding enters the pooling
        idx = np.flatnonzero(lens == L)
        for i in range(0, len(idx), bs):
            b = idx[i : i + bs]
            batch = [flat[j] for j in b]
            if pad is None:
                out = embed(model, tok, model_name, batch, pool)
            else:
                out = embed(model, tok, model_name, pad_n(batch, pad[0], pad[1]), pool, ignore_id=pad[2])
            if E is None:
                E = np.zeros((len(flat), out.shape[1]), np.float32)
            E[b] = out
            done += len(b)
        print(f"  length {L}: {done:,}/{len(flat):,} [{time.time() - t0:.0f}s]", flush=True)
    out, k = {}, 0
    for s in SETS:
        out[s] = E[k : k + len(seqs[s])]
        k += len(seqs[s])
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **out, inputs=z["inputs"], model=model_name, pool=pool)
    print(f"  -> {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=int, help=f"1-{len(JOBS)}: every (task, configuration) pair, task-major")
    a = ap.parse_args()
    if not a.index or not 1 <= a.index <= len(JOBS):
        raise SystemExit(f"--index 1-{len(JOBS)}")
    run(*JOBS[a.index - 1])


if __name__ == "__main__":
    main()
