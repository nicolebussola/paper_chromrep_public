"""Own-chromosome neighbour rate at every layer of a probe model, with and without GC."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import time
from itertools import product

import numpy as np

from chromrep import paths as CP
from chromrep.configs import GC_CMAP  # noqa: E402

G = CP.RESULTS
FIG = CP.FIGURES
FASTA = CP.FASTA
CHUNK = 131072
CKPT = {"hyena": (CP.HYENA_ZEROSHOT, "auto"), "caduceus": (CP.CADUCEUS, "mlm"), "ntv3": (CP.NTV3, "mlm")}
WINDOWS = G / "refwin_hyena_zeroshot_full.npz"
K4 = {"".join(p): i for i, p in enumerate(product("ACGT", repeat=4))}


def kmer4(seq):
    lut = np.full(256, -1, np.int64)
    for b, v in zip(b"ACGT", range(4)):
        lut[b] = v
    x = lut[np.frombuffer(seq.encode(), np.uint8)]
    code = x[:-3] * 64 + x[1:-2] * 16 + x[2:-1] * 4 + x[3:]
    ok = (x[:-3] >= 0) & (x[1:-2] >= 0) & (x[2:-1] >= 0) & (x[3:] >= 0)
    c = np.bincount(code[ok], minlength=256).astype(np.float32)
    return c / c.sum()


def neighbour_rate(X, chrom, start, k=10, excl=10, metric="cos"):
    """Mean fraction of each window's k nearest neighbours on its own chromosome."""
    if metric == "cos":
        U = X / np.linalg.norm(X, axis=1, keepdims=True)
        S = U @ U.T
    else:  # 1-D Euclidean (GC alone)
        S = -np.abs(X[:, None, 0] - X[None, :, 0])
    same = chrom[:, None] == chrom[None, :]
    near = same & (np.abs(start[:, None] - start[None, :]) <= excl * CHUNK)
    S = np.where(near, -np.inf, S)  # also removes self
    nb = np.argpartition(-S, k, axis=1)[:, :k]
    return float((chrom[nb] == chrom[:, None]).mean())


def residualise(X, gc):
    D = np.column_stack([np.ones_like(gc), gc, gc**2])
    beta, *_ = np.linalg.lstsq(D, X, rcond=None)
    return X - D @ beta


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", choices=sorted(CKPT), required=True)
    a.add_argument("--per-chrom", type=int, default=100)
    a.add_argument("--seed", type=int, default=7)
    a = a.parse_args()
    import pyfaidx
    import torch
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    z = np.load(WINDOWS, allow_pickle=True)
    rc, rs = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
    o = np.lexsort((rs, rc))
    rc, rs = rc[o], rs[o]
    rng = np.random.default_rng(a.seed)
    sel = np.sort(
        np.concatenate([rng.choice(np.flatnonzero(rc == c), a.per_chrom, replace=False) for c in np.unique(rc)])
    )
    chrom, start = rc[sel], rs[sel]
    print(f"{a.model}: {len(sel):,} windows, {a.per_chrom} per chromosome", flush=True)

    path, kind = CKPT[a.model]
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = (
        (AutoModel if kind == "auto" else AutoModelForMaskedLM)
        .from_pretrained(path, trust_remote_code=True)
        .eval()
        .cuda()
    )
    last = a.model == "hyena"
    handles, M, L, gc, k4, t0 = {}, [], [], [], [], time.time()
    for n, (c, s) in enumerate(zip(chrom, start)):
        if c not in handles:
            handles[c] = pyfaidx.Fasta(str(FASTA / f"chr{c}.fa"))
        seq = str(handles[c][f"chr{c}"][int(s) - 1 : int(s) - 1 + CHUNK]).upper()
        acgt = sum(seq.count(b) for b in "ACGT")
        gc.append((seq.count("G") + seq.count("C")) / acgt)
        k4.append(kmer4(seq))
        ids = tok([seq], return_tensors="pt", truncation=True, max_length=160002)["input_ids"].cuda()
        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True)
            hs = out["hidden_states"] if isinstance(out, dict) else out.hidden_states
            M.append(torch.stack([h[0].float().mean(0) for h in hs]).cpu().numpy())
            if last:
                L.append(torch.stack([h[0, -1].float() for h in hs]).cpu().numpy())
        del out, hs
        if (n + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  {n + 1}/{len(sel)} [{el:.0f}s, eta {(len(sel) - n - 1) * el / (n + 1) / 60:.0f} min]", flush=True)
    M = np.stack(M)
    L = np.stack(L) if last else None
    gc, k4 = np.array(gc, np.float64), np.stack(k4)
    np.savez(
        G / f"layer_chrom_{a.model}.npz",
        mean=M,
        **({"last": L} if last else {}),
        chrom=chrom,
        start=start,
        gc=gc,
        k4=k4,
    )

    n_layers = M.shape[1]
    chance = (a.per_chrom - 1) / (len(sel) - 1)
    k4z = (k4 - k4.mean(0)) / (k4.std(0) + 1e-12)
    res = {
        "model": a.model,
        "n_windows": int(len(sel)),
        "per_chrom": a.per_chrom,
        "k": 10,
        "exclude_same_chrom_within_windows": 10,
        "chance": chance,
        "baseline_4mer": neighbour_rate(k4z, chrom, start),
        "baseline_gc_only": neighbour_rate(gc[:, None], chrom, start, metric="abs"),
        "layer_0": "token embeddings (mean = base composition)",
        "pools": {},
    }
    print(
        f"chance {chance:.3f} | 4-mers {res['baseline_4mer']:.3f} | GC alone {res['baseline_gc_only']:.3f}", flush=True
    )
    pools = {"mean": M} | ({"last": L} if last else {})
    for p, A in pools.items():
        rows = []
        for j in range(n_layers):
            X = A[:, j].astype(np.float64)
            U = X / np.linalg.norm(X, axis=1, keepdims=True)
            r = {
                "layer": j,
                "same_chrom_rate": neighbour_rate(U, chrom, start),
                "same_chrom_rate_gc_removed": neighbour_rate(residualise(U, gc), chrom, start),
                "gc_r2": float(1 - residualise(U, gc).var(0).sum() / (U - U.mean(0)).var(0).sum()),
            }
            rows.append(r)
            print(
                f"{p} layer {j:2d}: same-chrom {r['same_chrom_rate']:.3f} | GC removed "
                f"{r['same_chrom_rate_gc_removed']:.3f} | GC explains {r['gc_r2']:.2f} of variance",
                flush=True,
            )
        res["pools"][p] = rows
    json.dump(res, open(G / f"layer_chrom_{a.model}.json", "w"), indent=1)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    cols = plt.get_cmap("tab20").colors + ((0.35, 0.35, 0.35), (0.75, 0.75, 0.75))
    for p, A in pools.items():
        fig, axes = plt.subplots(n_layers, 2, figsize=(7, 3.2 * n_layers))
        for j in range(n_layers):
            U = A[:, j] / np.linalg.norm(A[:, j], axis=1, keepdims=True)
            Y = umap.UMAP(n_neighbors=30, min_dist=0.3, metric="cosine", random_state=0).fit_transform(U)
            r = res["pools"][p][j]
            ax = axes[j, 0]
            sc = ax.scatter(Y[:, 0], Y[:, 1], c=gc * 100, cmap=GC_CMAP, s=2, linewidths=0)
            fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.01, label="GC (%)")
            ax.set_ylabel(f"layer {j}", fontsize=10)
            ax = axes[j, 1]
            for ci, c in enumerate(np.unique(chrom)):
                m = chrom == c
                ax.scatter(Y[m, 0], Y[m, 1], color=cols[ci], s=2, linewidths=0)
                ax.text(
                    *np.median(Y[m], 0),
                    str(c),
                    fontsize=6.5,
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7),
                )
            ax.set_title(
                f"same-chrom neighbours {r['same_chrom_rate']:.2f} "
                f"(GC removed {r['same_chrom_rate_gc_removed']:.2f})",
                fontsize=8,
            )
            for ax in axes[j]:
                ax.set_xticks([])
                ax.set_yticks([])
        axes[0, 0].set_title("coloured by GC", fontsize=9)
        fig.suptitle(
            f"{a.model} ({p} pooling) | chance {chance:.2f}, 4-mers "
            f"{res['baseline_4mer']:.2f}, GC alone {res['baseline_gc_only']:.2f}",
            fontsize=10,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.995))
        dest = FIG / f"fig_layer_umap_{a.model}_{p}.png"
        fig.savefig(dest, dpi=130)
        plt.close(fig)
        print(f"-> {dest}", flush=True)


if __name__ == "__main__":
    main()
