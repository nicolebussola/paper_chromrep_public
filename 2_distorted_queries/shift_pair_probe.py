"""Retrieval of shifted queries, reference windows and people; also the people's haplotype reader."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import time

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

FASTA = CP.FASTA
HAPS = CP.HAPS
REF = CP.REFWIN_INDEX
CKPT = CP.HYENA_ZEROSHOT
OUT = CP.RESULTS / "shift_pair_probe.json"
CHUNK = 131072
SHIFTS = [4096, 16384, 65536, 126976]
N_PATIENTS_TOTAL = 11593  # haplotype_sequences_all cohort size, all chromosomes


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument("--per-chrom", type=int, default=100)
    a.add_argument("--n-control", type=int, default=100)
    a.add_argument("--seed", type=int, default=23)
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
        "--shifts",
        type=lambda s: [int(x) for x in s.split(",")],
        default=SHIFTS,
        help="comma-separated shift sizes in bp",
    )
    a.add_argument(
        "--records",
        default="",
        help="also save per-query best window, ranks and top-5 to this npz " "(shift_failure_anatomy.py layout)",
    )
    return a.parse_args()


class PatientChunks:
    """Real hap1 (or hap2) of a fixed patient panel, stitched across chunk boundaries; None when anything is missing."""

    def __init__(self, root, patient_idxs, hap=1):
        self.root = root
        self.patients = list(patient_idxs)
        self.hap = hap
        self._cache = {}

    def _load(self, chrom, chunk_id):
        key = (chrom, chunk_id)
        if key in self._cache:
            return self._cache[key]
        path = self.root / f"chr{chrom}" / f"chunk_{chunk_id}_haplotypes.npz"
        if not path.exists():
            self._cache[key] = None
            return None
        z = np.load(path, allow_pickle=True)
        key = f"hap{self.hap}_seqs"
        if key not in z.files:
            raise SystemExit(f"{path} has no {key} (has {z.files})")
        rows = z[key]
        d = {p: str(rows[p]) for p in self.patients if p < len(rows)}
        self._cache[key] = d
        return d

    def seq_at(self, chrom, patient, start0, length, chunk=CHUNK):
        cid0, cid1 = start0 // chunk, (start0 + length - 1) // chunk
        parts = []
        for cid in range(cid0, cid1 + 1):
            d = self._load(chrom, cid)
            if d is None or patient not in d:
                return None
            parts.append(d[patient])
        full = "".join(parts)
        off = start0 - cid0 * chunk
        sub = full[off : off + length]
        return sub.upper() if len(sub) == length else None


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

    # order within a chromosome, so match distance is counted in windows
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
    print(
        f"database {len(rc):,} windows, {len(np.unique(rc))} chromosomes, " f"{len(nxt):,} have a right-hand neighbour",
        flush=True,
    )

    rng = np.random.default_rng(a.seed)
    sel = []
    for c in np.unique(rc):
        pool = np.array([i for i in np.flatnonzero(rc == c) if i in nxt])
        take = min(a.per_chrom, len(pool))
        sel.extend(rng.choice(pool, take, replace=False).tolist())
        if take < a.per_chrom:
            print(f"  chr{c}: only {take} eligible windows", flush=True)
    sel = np.array(sorted(sel))
    print(f"{len(sel):,} query windows selected", flush=True)

    pats = [None]
    pc = None
    if a.n_patients:
        prng = np.random.default_rng(a.patient_seed)
        pats = np.sort(prng.choice(N_PATIENTS_TOTAL, a.n_patients, replace=False)).tolist()
        pc = PatientChunks(HAPS, pats)
        print(
            f"patient mode: {len(pats)} real hap1 haplotypes per window "
            f"-> {len(sel) * len(pats):,} queries per manipulation size, "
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

    def embed(seq):
        enc = tok([seq], return_tensors="pt", truncation=True, max_length=160002, return_attention_mask=True)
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
                v = v.float().cpu().numpy()[0]
            else:
                m = am.unsqueeze(-1).to(hs.dtype)
                v = ((hs * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy()[0]
        del hs
        return v / np.linalg.norm(v)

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
        "shifts": {},
    }

    # ---- control: does a freshly embedded window match its stored (reference) vector? ---
    ctl = rng.choice(sel, min(a.n_control, len(sel)), replace=False)
    c0, t0 = [], time.time()
    for i in ctl:
        for p in pats:
            s = query_seq_at(int(rc[i]), int(rs[i]) - 1, CHUNK, p)
            if s is None or len(s) < CHUNK:
                continue
            c0.append(float(embed(s) @ E[i]))
    res["shift_0_control"] = {"n": len(c0), "cos_to_own_window": stats(c0)}
    print(
        f"\nshift 0 control, n={len(c0)}: cos to own stored window "
        f"{np.mean(c0):.6f} +- {np.std(c0, ddof=1):.6f} "
        f"(min {np.min(c0):.6f})  [{time.time()-t0:.0f}s]",
        flush=True,
    )

    # ---- the four shifts --------------------------------------------------
    recs = {"database_chrom": rc, "database_start": rs, "database_order": order}
    for sh in a.shifts:
        t0 = time.time()
        co, cn, cb, off, same, rk_o, rk_n = [], [], [], [], [], [], []
        qi, bi, tk = [], [], []
        n_done, n_total = 0, len(sel) * len(pats)
        for i in sel:
            c, s0 = int(rc[i]), int(rs[i]) - 1
            for p in pats:
                s = query_seq_at(c, s0 + sh, CHUNK, p)
                n_done += 1
                if s is None or len(s) < CHUNK or s.count("N") > 0.02 * CHUNK:
                    continue
                q = embed(s)
                S = E @ q
                b = int(S.argmax())
                j = nxt[int(i)]
                co.append(float(S[i]))
                cn.append(float(S[j]))
                cb.append(float(S[b]))
                rk_o.append(int((S > S[i]).sum()))
                rk_n.append(int((S > S[j]).sum()))
                same.append(bool(rc[b] == c))
                off.append(int(order[b] - order[i]) if rc[b] == c else None)
                if a.records:
                    qi.append(int(i))
                    bi.append(b)
                    tk.append(np.argsort(-S)[:5])
                if n_done % 250 == 0:
                    print(f"  shift {sh}: {n_done}/{n_total} " f"[{time.time()-t0:.0f}s]", flush=True)
        if a.records:
            pre = f"s{sh}_"
            recs.update(
                {
                    pre + "q": np.array(qi, np.int32),
                    pre + "best": np.array(bi, np.int32),
                    pre + "rank_orig": np.array(rk_o, np.int32),
                    pre + "rank_next": np.array(rk_n, np.int32),
                    pre + "cos_orig": np.array(co, np.float32),
                    pre + "cos_next": np.array(cn, np.float32),
                    pre + "cos_best": np.array(cb, np.float32),
                    pre + "top5": np.array(tk, np.int32),
                }
            )
            np.savez_compressed(a.records, **recs)
        o = np.array([x for x in off if x is not None])
        d = {
            "n": len(co),
            "shares_with_original": (CHUNK - sh) / CHUNK,
            "shares_with_next": sh / CHUNK,
            "cos_to_original_window": stats(co),
            "cos_to_next_window": stats(cn),
            "cos_to_best_match": stats(cb),
            "rank_of_original_median": float(np.median(rk_o)),
            "rank_of_next_median": float(np.median(rk_n)),
            "best_is_original": float(np.mean(np.array(off) == 0)),
            "best_is_next": float(np.mean(np.array(off) == 1)),
            "best_is_original_or_next": float(
                np.mean(np.isin(np.array([x if x is not None else -999 for x in off]), [0, 1]))
            ),
            "best_on_same_chromosome": float(np.mean(same)),
            "best_offset_windows_median_abs": float(np.median(np.abs(o))) if len(o) else None,
            "best_offset_windows_hist": (
                {str(k): int(v) for k, v in zip(*np.unique(np.clip(o, -5, 5), return_counts=True))} if len(o) else {}
            ),
        }
        res["shifts"][str(sh)] = d
        print(
            f"\nshift {sh:>7,}  ({100*d['shares_with_original']:.1f}% original "
            f"/ {100*d['shares_with_next']:.1f}% next)  n={d['n']}",
            flush=True,
        )
        print(
            f"   cos to original   {d['cos_to_original_window']['mean']:.6f} "
            f"+- {d['cos_to_original_window']['sd']:.6f}",
            flush=True,
        )
        print(
            f"   cos to next       {d['cos_to_next_window']['mean']:.6f} " f"+- {d['cos_to_next_window']['sd']:.6f}",
            flush=True,
        )
        print(
            f"   cos to best match {d['cos_to_best_match']['mean']:.6f} " f"+- {d['cos_to_best_match']['sd']:.6f}",
            flush=True,
        )
        print(
            f"   best is original {d['best_is_original']:.4f}   "
            f"best is next {d['best_is_next']:.4f}   "
            f"best on same chromosome {d['best_on_same_chromosome']:.4f}",
            flush=True,
        )
        print(
            f"   median rank: original {d['rank_of_original_median']:.0f}, "
            f"next {d['rank_of_next_median']:.0f}   "
            f"[{time.time()-t0:.0f}s]",
            flush=True,
        )
        json.dump(res, open(a.out, "w"), indent=2)

    json.dump(res, open(a.out, "w"), indent=2)
    print(f"\nSaved -> {a.out}")


if __name__ == "__main__":
    main()
