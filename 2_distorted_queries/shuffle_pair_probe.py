"""Retrieval of block-shuffled and scattered-shuffle queries."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import time
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

FASTA = CP.FASTA
HAPS = CP.HAPS
REF = CP.REFWIN_INDEX
CKPT = CP.HYENA_ZEROSHOT
OUT = CP.RESULTS / "shuffle_pair_probe.json"
CHUNK = 131072
BLOCKS = [4096, 16384, 65536, 126976]
N_PATIENTS_TOTAL = 11593  # haplotype_sequences_all cohort size, all chromosomes

import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parent))
from shift_pair_probe import PatientChunks  # noqa: E402


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument("--per-chrom", type=int, default=100)
    a.add_argument("--n-control", type=int, default=100)
    a.add_argument("--seed", type=int, default=23)  # same as the other jobs
    a.add_argument("--out", default=str(OUT))
    a.add_argument(
        "--checkpoint",
        default=CKPT,
        help="override the checkpoint (default: public HyenaDNA), e.g. to test " "the untrained public model",
    )
    a.add_argument(
        "--ref",
        default=str(REF),
        help="reference database matching --checkpoint's embedding "
        "space -- must come from embed_reference_windows.py "
        "run with the SAME model",
    )
    a.add_argument(
        "--n-patients",
        type=int,
        default=0,
        help="0 = query the reference genome (original behaviour). "
        ">0 = ALSO query this many real hap1 haplotypes per "
        "window, drawn once and reused across every window, "
        "still scored against the reference database",
    )
    a.add_argument(
        "--patient-seed",
        type=int,
        default=11,
        help="separate rng from --seed, so the window selection is " "untouched by how many patients are requested",
    )
    a.add_argument(
        "--model-kind",
        choices=("hyena", "masked_lm"),
        default="hyena",
        help="hyena = plain AutoModel (HyenaDNA). "
        "masked_lm = AutoModelForMaskedLM "
        "with output_hidden_states=True (caduceus/ntv3)",
    )
    a.add_argument(
        "--pool",
        choices=("mean", "last"),
        default="mean",
        help="must match the pooling --ref was built with -- " "last is scoped to HyenaDNA only",
    )
    a.add_argument(
        "--arms",
        default="start,end",
        help="comma list of start, end, scatter.  scatter permutes "
        "bases at positions drawn uniformly across the whole "
        "window instead of one contiguous block",
    )
    a.add_argument(
        "--fractions",
        default="0.0003,0.001,0.003,0.01,0.03,0.1,0.3,1.0",
        help="scatter arm: share of the window's A/C/G/T positions permuted",
    )
    a.add_argument(
        "--only",
        default="",
        help="comma list of arm:block_bp (e.g. end:65536) to run; every other "
        "block condition is fast-forwarded through perm_rng without embedding, "
        "so the shuffles are the ones a full run would draw",
    )
    a.add_argument(
        "--usable-mask",
        default="",
        help="npz of which (window, patient) queries pass the length/N filter: read "
        "if it exists (fast-forward then needs no sequence loads), written by "
        "--no-embed",
    )
    a.add_argument(
        "--records",
        default="",
        help="also save each query's true window and best match to this npz "
        "(<arm><N>_q / <arm><N>_best, the truncation probe's layout)",
    )
    a.add_argument(
        "--no-embed",
        action="store_true",
        help="CPU check: build the queries and record bases_changed only, to prove "
        "the stream against a finished run",
    )
    return a.parse_args()


def stats(v):
    v = np.asarray(v, float)
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def main():
    a = parse_args()
    import pyfaidx

    only = None
    if a.only:
        only = {(s.split(":")[0], int(s.split(":")[1])) for s in a.only.split(",")}
        if any(arm == "scatter" for arm, _ in only) or "scatter" in a.arms.split(","):
            raise SystemExit("--only supports the block arms only")

    z = np.load(a.ref, allow_pickle=True)
    E = z["emb"].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    rc = z["chrom"].astype(int)
    rs = z["chunk_start"].astype(np.int64)

    order = np.full(len(rc), -1, np.int64)
    nxt = {}
    for c in np.unique(rc):
        idx = np.flatnonzero(rc == c)
        idx = idx[np.argsort(rs[idx])]
        order[idx] = np.arange(len(idx))
        pos = {int(s): i for i, s in zip(idx, rs[idx])}
        for i in idx:
            k = pos.get(int(rs[i]) + CHUNK)
            if k is not None:
                nxt[int(i)] = int(k)

    # identical to the shift and truncation jobs, so all three share windows
    rng = np.random.default_rng(a.seed)
    sel = []
    for c in np.unique(rc):
        pool = np.array([i for i in np.flatnonzero(rc == c) if i in nxt])
        take = min(a.per_chrom, len(pool))
        sel.extend(rng.choice(pool, take, replace=False).tolist())
    sel = np.array(sorted(sel))
    print(f"{len(sel):,} query windows (same set as the shift/cut jobs)", flush=True)

    pats = [None]
    pc = None
    if a.n_patients:
        prng = np.random.default_rng(a.patient_seed)
        pats = np.sort(prng.choice(N_PATIENTS_TOTAL, a.n_patients, replace=False)).tolist()
        pc = PatientChunks(HAPS, pats)
        print(
            f"patient mode: {len(pats)} real hap1 haplotypes per window "
            f"-> {len(sel) * len(pats):,} queries per block size, "
            f"patients {pats}",
            flush=True,
        )

    if a.no_embed:
        pass
    else:
        import torch
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.checkpoint, trust_remote_code=True)
    if a.no_embed:
        model = None
    elif a.model_kind == "masked_lm":
        from transformers import AutoModelForMaskedLM

        model = AutoModelForMaskedLM.from_pretrained(a.checkpoint, trust_remote_code=True).eval().cuda()
    else:
        model = AutoModel.from_pretrained(a.checkpoint, trust_remote_code=True).eval().cuda()

    handles = {}

    def seq_at(c, start, length):
        if c not in handles:
            handles[c] = pyfaidx.Fasta(str(FASTA / f"chr{c}.fa"))
        k = f"chr{c}" if f"chr{c}" in handles[c] else list(handles[c].keys())[0]
        return str(handles[c][k][start : start + length]).upper()

    def query_seq_at(c, start, length, patient):
        if patient is None:
            return seq_at(c, start, length)
        return pc.seq_at(c, patient, start, length)

    def embed(seqs):
        enc = tok(seqs, return_tensors="pt", truncation=True, max_length=160002, return_attention_mask=True)
        ids = enc["input_ids"].cuda()
        am = enc.get("attention_mask")
        am = (ids != tok.pad_token_id).long() if am is None else am.cuda()
        with torch.no_grad():
            if a.model_kind == "masked_lm":
                o = model(input_ids=ids, output_hidden_states=True)
                if isinstance(o, dict):
                    hs = o.get("last_hidden_state")
                    if hs is None:
                        hs = o["hidden_states"][-1]
                else:
                    hs = getattr(o, "last_hidden_state", None)
                    if hs is None:
                        hs = o.hidden_states[-1]
            else:
                hs = model(input_ids=ids).last_hidden_state
            if a.pool == "last":
                last_idx = am.sum(1) - 1
                v = hs[torch.arange(hs.size(0), device=hs.device), last_idx]
                v = v.float().cpu().numpy()
            else:
                m = am.unsqueeze(-1).to(hs.dtype)
                v = ((hs * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy()
        del hs
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    res = {
        "database_windows": int(len(rc)),
        "per_chrom": a.per_chrom,
        "n_windows": int(len(sel)),
        "chunk_bp": CHUNK,
        "checkpoint": a.checkpoint,
        "pool": a.pool,
        "n_patients": a.n_patients,
        "patients": pats if a.n_patients else [],
        "query_source": "patient_hap1" if a.n_patients else "reference_genome",
        "blocks": BLOCKS,
        "arms": {},
        # chance that a random best match lands on the query's chromosome
        "same_chromosome_chance": float(np.mean([(rc == rc[i]).mean() for i in sel])),
    }
    arms = a.arms.split(",")
    fractions = [float(f) for f in a.fractions.split(",")]
    if "scatter" in arms:
        res["scatter_fractions"] = fractions

    # the control draws from rng, not perm_rng, so skipping it leaves the shuffles unchanged
    if only is None and not a.no_embed:
        ctl = rng.choice(sel, min(a.n_control, len(sel)), replace=False)
        c0 = []
        for i in ctl:
            for p in pats:
                s = query_seq_at(int(rc[i]), int(rs[i]) - 1, CHUNK, p)
                if s is not None and len(s) == CHUNK:
                    c0.append(float(embed([s])[0] @ E[i]))
        res["full_length_control"] = {"n": len(c0), "cos_to_own_window": stats(c0)}
        print(f"full-length control n={len(c0)}: {np.mean(c0):.6f} " f"+- {np.std(c0, ddof=1):.6f}", flush=True)
    if only is not None:
        res["only"] = sorted(f"{arm}:{N}" for arm, N in only)

    perm_rng = np.random.default_rng(a.seed + 1)
    usable = {}  # (window, patient) -> passes the length/N filter; the filter depends on sequence only
    if a.usable_mask and Path(a.usable_mask).exists() and not a.no_embed:
        mz = np.load(a.usable_mask)
        if (
            int(mz["seed"]) != a.seed
            or int(mz["patient_seed"]) != a.patient_seed
            or not np.array_equal(mz["sel"], sel)
            or list(mz["patients"]) != [-1 if p is None else p for p in pats]
        ):
            raise SystemExit(f"{a.usable_mask}: built for a different window or patient draw")
        usable = {(int(i), None if p == -1 else int(p)): bool(ok) for i, p, ok in zip(mz["win"], mz["pat"], mz["ok"])}
        print(f"usable mask: {sum(usable.values()):,} of {len(usable):,} queries usable", flush=True)

    recs = {}
    for arm in arms:
        res["arms"][arm] = {}
        sizes = [int(round(f * CHUNK)) for f in fractions] if arm == "scatter" else BLOCKS
        for N in sizes:
            t0 = time.time()
            if only is not None and (arm, N) not in only:
                # consume the same draws as the full run: one permutation of N per usable query
                dummy = np.zeros(N, np.uint8)
                k = 0
                for i in sel:
                    c, s0 = int(rc[i]), int(rs[i]) - 1
                    for p in pats:
                        key = (int(i), p)
                        if key not in usable:
                            s = query_seq_at(c, s0, CHUNK, p)
                            usable[key] = not (s is None or len(s) != CHUNK or s.count("N") > 0.02 * CHUNK)
                        if usable[key]:
                            perm_rng.permutation(dummy)
                            k += 1
                print(f"  fast-forwarded {arm} {N}: {k} permutations [{time.time()-t0:.0f}s]", flush=True)
                continue
            co, cn, cb, off, same, rk_o, rk_n, changed = [], [], [], [], [], [], [], []
            qi, bi = [], []
            n_done, n_total = 0, len(sel) * len(pats)
            for i in sel:
                c, s0 = int(rc[i]), int(rs[i]) - 1
                for p in pats:
                    s = query_seq_at(c, s0, CHUNK, p)
                    n_done += 1
                    ok = not (s is None or len(s) != CHUNK or s.count("N") > 0.02 * CHUNK)
                    usable[(int(i), p)] = ok
                    if not ok:
                        continue
                    u = np.frombuffer(s.encode(), dtype=np.uint8).copy()
                    orig = u.copy()
                    if arm == "scatter":
                        # N stays in place, so the A/C/G/T counts are exactly preserved
                        acgt = np.flatnonzero(u != ord("N"))
                        pos = perm_rng.choice(acgt, min(N, len(acgt)), replace=False)
                        u[pos] = u[perm_rng.permutation(pos)]
                    else:
                        lo = 0 if arm == "start" else CHUNK - N
                        u[lo : lo + N] = perm_rng.permutation(u[lo : lo + N])
                    # a permuted position can draw its own base back, so fewer bases change than are permuted
                    changed.append(int((u != orig).sum()))
                    if a.no_embed:
                        continue
                    q = embed([u.tobytes().decode()])[0]
                    S = E @ q
                    b = int(S.argmax())
                    j = nxt[int(i)]
                    co.append(float(S[i]))
                    cn.append(float(S[j]))
                    cb.append(float(S[b]))
                    rk_o.append(int((S > S[i]).sum()))
                    rk_n.append(int((S > S[j]).sum()))
                    same.append(bool(rc[b] == rc[i]))
                    off.append(int(order[b] - order[i]) if rc[b] == rc[i] else None)
                    if a.records:
                        qi.append(int(i))
                        bi.append(b)
                    if n_done % 250 == 0:
                        print(f"  {arm} {N}: {n_done}/{n_total} " f"[{time.time()-t0:.0f}s]", flush=True)
            if a.no_embed:
                res["arms"][arm][str(N)] = {"n": len(changed), "block_bp": N, "bases_changed": stats(changed)}
                print(
                    f"  no-embed {arm} {N}: n={len(changed)} bases_changed mean "
                    f"{np.mean(changed):.6f} [{time.time()-t0:.0f}s]",
                    flush=True,
                )
                json.dump(res, open(a.out, "w"), indent=2)
                continue
            o = np.array([x for x in off if x is not None])
            d = {
                "n": len(co),
                "block_bp": N,
                "fraction_destroyed": N / CHUNK,
                "bases_changed": stats(changed),
                "cos_to_original_window": stats(co),
                "cos_to_next_window": stats(cn),
                "cos_to_best_match": stats(cb),
                "rank_of_original_median": float(np.median(rk_o)),
                "rank_of_next_median": float(np.median(rk_n)),
                "n_best_is_original": int(np.sum(np.array(off) == 0)),
                "n_best_is_next": int(np.sum(np.array(off) == 1)),
                "best_is_original": float(np.mean(np.array(off) == 0)),
                "best_is_next": float(np.mean(np.array(off) == 1)),
                "best_on_same_chromosome": float(np.mean(same)),
                "best_offset_windows_median_abs": float(np.median(np.abs(o))) if len(o) else None,
                "best_offset_windows_hist": (
                    {str(k): int(v) for k, v in zip(*np.unique(np.clip(o, -5, 5), return_counts=True))}
                    if len(o)
                    else {}
                ),
            }
            res["arms"][arm][str(N)] = d
            if a.records:
                recs[f"{arm}{N}_q"] = np.array(qi, np.int32)
                recs[f"{arm}{N}_best"] = np.array(bi, np.int32)
                np.savez_compressed(a.records, **recs)
            print(
                f"\nshuffle {arm} {N:>7,}  " f"({100*d['fraction_destroyed']:.1f}% of the window)  " f"n={d['n']}",
                flush=True,
            )
            print(
                f"   cos original   {d['cos_to_original_window']['mean']:.6f} "
                f"+- {d['cos_to_original_window']['sd']:.6f}",
                flush=True,
            )
            print(
                f"   cos next       {d['cos_to_next_window']['mean']:.6f} " f"+- {d['cos_to_next_window']['sd']:.6f}",
                flush=True,
            )
            print(
                f"   cos best       {d['cos_to_best_match']['mean']:.6f} " f"+- {d['cos_to_best_match']['sd']:.6f}",
                flush=True,
            )
            print(
                f"   best is original {d['n_best_is_original']}/{d['n']} "
                f"({d['best_is_original']:.4f})   "
                f"next {d['n_best_is_next']}/{d['n']}   "
                f"same chromosome {d['best_on_same_chromosome']:.4f}",
                flush=True,
            )
            print(
                f"   median rank: original {d['rank_of_original_median']:.0f}, "
                f"next {d['rank_of_next_median']:.0f}  "
                f"[{time.time()-t0:.0f}s]",
                flush=True,
            )
            json.dump(res, open(a.out, "w"), indent=2)

    json.dump(res, open(a.out, "w"), indent=2)
    if a.no_embed and a.usable_mask:
        keys = sorted(usable)
        np.savez(
            a.usable_mask,
            seed=a.seed,
            patient_seed=a.patient_seed,
            sel=sel,
            patients=np.array([-1 if p is None else p for p in pats]),  # -1: the reference, no person
            win=np.array([k[0] for k in keys]),
            pat=np.array([-1 if k[1] is None else k[1] for k in keys]),
            ok=np.array([usable[k] for k in keys]),
        )
        print(f"usable mask -> {a.usable_mask} ({sum(usable.values()):,} of {len(keys):,} usable)")
    print(f"\nSaved -> {a.out}")


if __name__ == "__main__":
    main()
