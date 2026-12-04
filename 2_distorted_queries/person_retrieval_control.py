"""Undistorted retrieval from the five people's haplotypes, per model."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py

HAPS = CP.HAPS
REF = CP.REFWIN_INDEX
CKPT = CP.HYENA_ZEROSHOT
OUT = CP.RESULTS / "person_retrieval_control.json"
CHUNK = 131072
N_PATIENTS_TOTAL = 11593

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shift_pair_probe import PatientChunks  # noqa: E402


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument("--per-chrom", type=int, default=100, help="must match the distortion probes")
    a.add_argument("--n-patients", type=int, default=5)
    a.add_argument("--seed", type=int, default=23)  # window draw, as the probes
    a.add_argument("--patient-seed", type=int, default=11)  # people, as the probes
    a.add_argument("--checkpoint", default=CKPT)
    a.add_argument("--ref", default=str(REF))
    a.add_argument("--model-kind", choices=("hyena", "masked_lm"), default="hyena")
    a.add_argument("--pool", choices=("mean", "last"), default="mean")
    a.add_argument("--out", default=str(OUT))
    return a.parse_args()


def stats(v):
    v = np.asarray(v, float)
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
        "q01": float(np.quantile(v, 0.01)),
        "q99": float(np.quantile(v, 0.99)),
    }


def main():
    a = parse_args()
    import pyfaidx  # noqa: F401  (PatientChunks needs it present)
    import torch
    from transformers import AutoModel, AutoTokenizer

    z = np.load(a.ref, allow_pickle=True)
    E = z["emb"].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    rc = z["chrom"].astype(int)
    rs = z["chunk_start"].astype(np.int64)

    nxt = {}
    for c in np.unique(rc):
        idx = np.flatnonzero(rc == c)
        idx = idx[np.argsort(rs[idx])]
        pos = {int(s): i for i, s in zip(idx, rs[idx])}
        for i in idx:
            k = pos.get(int(rs[i]) + CHUNK)
            if k is not None:
                nxt[int(i)] = int(k)

    # identical draw to the shift/truncation/shuffle probes, so the rows are paired
    rng = np.random.default_rng(a.seed)
    sel = []
    for c in np.unique(rc):
        pool = np.array([i for i in np.flatnonzero(rc == c) if i in nxt])
        sel.extend(rng.choice(pool, min(a.per_chrom, len(pool)), replace=False).tolist())
    sel = np.array(sorted(sel))

    prng = np.random.default_rng(a.patient_seed)
    pats = np.sort(prng.choice(N_PATIENTS_TOTAL, a.n_patients, replace=False)).tolist()
    pc = PatientChunks(HAPS, pats)
    print(
        f"{len(sel):,} windows x {len(pats)} people = {len(sel)*len(pats):,} queries "
        f"against {len(E):,} reference windows; patients {pats}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(a.checkpoint, trust_remote_code=True)
    if a.model_kind == "masked_lm":
        from transformers import AutoModelForMaskedLM

        model = AutoModelForMaskedLM.from_pretrained(a.checkpoint, trust_remote_code=True).eval().cuda()
    else:
        model = AutoModel.from_pretrained(a.checkpoint, trust_remote_code=True).eval().cuda()

    def embed(seqs):
        enc = tok(seqs, return_tensors="pt", truncation=True, max_length=160002, return_attention_mask=True)
        ids = enc["input_ids"].cuda()
        am = enc.get("attention_mask")
        am = (ids != tok.pad_token_id).long() if am is None else am.cuda()
        with torch.no_grad():
            if a.model_kind == "masked_lm":
                # as in shuffle_pair_probe.embed: `or` on a tensor calls bool() and raises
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
                v = hs[torch.arange(hs.size(0), device=hs.device), am.sum(1) - 1].float().cpu().numpy()
            else:
                m = am.unsqueeze(-1).to(hs.dtype)
                v = ((hs * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy()
        del hs
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    top1 = top5 = same = 0
    n = 0
    marg, cos_true, rank_o, msd = [], [], [], []
    t0 = time.time()
    total = len(sel) * len(pats)
    for i in sel:
        c, s0 = int(rc[i]), int(rs[i]) - 1
        for p in pats:
            s = pc.seq_at(c, p, s0, CHUNK)
            if s is None or len(s) != CHUNK or s.count("N") > 0.02 * CHUNK:
                continue
            q = embed([s])[0]
            S = E @ q
            b = int(S.argmax())
            n += 1
            top1 += int(b == int(i))
            r = int((S > S[i]).sum())
            rank_o.append(r)
            top5 += int(r < 5)
            same += int(rc[b] == c)
            others = np.delete(S, int(i))
            best_other = float(others.max())
            marg.append(float(S[i]) - best_other)
            msd.append((float(S[i]) - best_other) / (float(others.std()) + 1e-12))
            cos_true.append(float(S[i]))
            if n % 250 == 0:
                el = time.time() - t0
                print(f"  {n:,}/{total:,}  top1 {top1/n:.4f}  [{el:.0f}s, eta {el/n*(total-n):.0f}s]", flush=True)

    res = {
        "database_windows": int(len(E)),
        "n_windows": int(len(sel)),
        "n_patients": len(pats),
        "patients": pats,
        "checkpoint": a.checkpoint,
        "ref": a.ref,
        "pool": a.pool,
        "model_kind": a.model_kind,
        "query_source": "patient_hap1, undistorted",
        "n_queries": n,
        "top1": top1 / n,
        "top5": top5 / n,
        "same_chromosome": same / n,
        "n_errors": n - top1,
        "rank_of_true_median": float(np.median(rank_o)),
        "cos_to_true_window": stats(cos_true),
        "margin_over_best_competitor": stats(marg),
        "margin_in_competitor_sd": stats(msd),
    }
    json.dump(res, open(a.out, "w"), indent=2)
    print(
        f"\n{n:,} queries: top1 {res['top1']:.6f} ({res['n_errors']} errors)  "
        f"top5 {res['top5']:.6f}  same chromosome {res['same_chromosome']:.6f}",
        flush=True,
    )
    print(
        f"margin median {res['margin_over_best_competitor']['median']:.3e}  "
        f"min {res['margin_over_best_competitor']['min']:.3e}  "
        f"in competitor SD {res['margin_in_competitor_sd']['median']:.4f}",
        flush=True,
    )
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
