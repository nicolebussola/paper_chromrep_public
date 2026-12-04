"""Retrieval of truncated queries, reference windows and people."""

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
OUT = CP.RESULTS / "truncation_pair_probe.json"
CHUNK = 131072
KEEPS = [126976, 114688, 65536, 4096]
N_PATIENTS_TOTAL = 11593  # haplotype_sequences_all cohort size, all chromosomes

import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parent))
from shift_pair_probe import PatientChunks  # noqa: E402


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument("--per-chrom", type=int, default=100)
    a.add_argument("--n-control", type=int, default=100)
    a.add_argument("--seed", type=int, default=23)  # same as the shift job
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
        "--only",
        default="",
        help="comma list of arm:keep (e.g. suffix:126976) to run just "
        "those conditions.  Truncation is deterministic, so a "
        "subset gives exactly the queries of a full run.",
    )
    a.add_argument(
        "--records",
        default="",
        help="also save each query's window and top match to this npz, " "in the shift probe's --records layout",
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
    import torch
    from transformers import AutoModel, AutoTokenizer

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

    # identical to the shift job, so both run on the same windows
    rng = np.random.default_rng(a.seed)
    sel = []
    for c in np.unique(rc):
        pool = np.array([i for i in np.flatnonzero(rc == c) if i in nxt])
        take = min(a.per_chrom, len(pool))
        sel.extend(rng.choice(pool, take, replace=False).tolist())
    sel = np.array(sorted(sel))
    print(f"{len(sel):,} query windows (same set as the shift job)", flush=True)

    pats = [None]
    pc = None
    if a.n_patients:
        prng = np.random.default_rng(a.patient_seed)
        pats = np.sort(prng.choice(N_PATIENTS_TOTAL, a.n_patients, replace=False)).tolist()
        pc = PatientChunks(HAPS, pats)
        print(
            f"patient mode: {len(pats)} real hap1 haplotypes per window "
            f"-> {len(sel) * len(pats):,} queries per keep length, "
            f"patients {pats}",
            flush=True,
        )

    tok = AutoTokenizer.from_pretrained(a.checkpoint, trust_remote_code=True)
    if a.model_kind == "masked_lm":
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
        """Embed equal-length sequences, so nothing is padded."""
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
        "keeps": KEEPS,
        "arms": {},
    }

    ctl = rng.choice(sel, min(a.n_control, len(sel)), replace=False)
    c0 = []
    for i in ctl:
        for p in pats:
            s = query_seq_at(int(rc[i]), int(rs[i]) - 1, CHUNK, p)
            if s is not None and len(s) == CHUNK:
                c0.append(float(embed([s])[0] @ E[i]))
    res["full_length_control"] = {"n": len(c0), "cos_to_own_window": stats(c0)}
    print(f"full-length control n={len(c0)}: {np.mean(c0):.6f} " f"+- {np.std(c0, ddof=1):.6f}", flush=True)

    only = {(x.split(":")[0], int(x.split(":")[1])) for x in a.only.split(",") if x}
    recs = {"database_chrom": rc.astype(np.int32), "database_start": rs, "database_order": order.astype(np.int32)}
    for arm in ("prefix", "suffix"):
        res["arms"][arm] = {}
        for L in KEEPS:
            if only and (arm, L) not in only:
                continue
            qi, bi = [], []
            t0 = time.time()
            # memory goes as batch x length, so hold the tokens per call fixed
            bs = int(min(64, max(1, CHUNK // L)))
            co, cn, cb, off, same, rk_o, rk_n = [], [], [], [], [], [], []
            buf, keep = [], []
            tasks = [(i, p) for i in sel for p in pats]
            for n_done, (i, p) in enumerate(tasks):
                c, s0 = int(rc[i]), int(rs[i]) - 1
                st = s0 if arm == "prefix" else s0 + (CHUNK - L)
                s = query_seq_at(c, st, L, p)
                if s is not None and len(s) == L and s.count("N") <= 0.02 * L:
                    buf.append(s)
                    keep.append(int(i))
                if len(buf) == bs or (n_done == len(tasks) - 1 and buf):
                    for q, i2 in zip(embed(buf), keep):
                        S = E @ q
                        b = int(S.argmax())
                        j = nxt[i2]
                        co.append(float(S[i2]))
                        cn.append(float(S[j]))
                        cb.append(float(S[b]))
                        rk_o.append(int((S > S[i2]).sum()))
                        rk_n.append(int((S > S[j]).sum()))
                        same.append(bool(rc[b] == rc[i2]))
                        off.append(int(order[b] - order[i2]) if rc[b] == rc[i2] else None)
                        if a.records:
                            qi.append(i2)
                            bi.append(b)
                    buf, keep = [], []
            o = np.array([x for x in off if x is not None])
            d = {
                "n": len(co),
                "keep_bp": L,
                "shares_with_original": L / CHUNK,
                "cos_to_original_window": stats(co),
                "cos_to_next_window": stats(cn),
                "cos_to_best_match": stats(cb),
                "rank_of_original_median": float(np.median(rk_o)),
                "rank_of_next_median": float(np.median(rk_n)),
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
            res["arms"][arm][str(L)] = d
            if a.records:
                recs[f"{arm}{L}_q"] = np.array(qi, np.int32)
                recs[f"{arm}{L}_best"] = np.array(bi, np.int32)
                np.savez_compressed(a.records, **recs)
            print(
                f"\n{arm} keep {L:>7,}  ({100*d['shares_with_original']:.1f}% " f"of the window)  n={d['n']}  bs={bs}",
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
                f"   best is original {d['best_is_original']:.4f}   "
                f"next {d['best_is_next']:.4f}   "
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
    print(f"\nSaved -> {a.out}")


if __name__ == "__main__":
    main()
