"""Embed every reference window with one model, mean or last-token pooled."""

import pathlib as _cr_pl
import sys as _cr_sys

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import time
from pathlib import Path

import numpy as np

from chromrep import paths as CP

FASTA = CP.FASTA

WINDOWS_22CHROM = CP.WINDOWS_22CHROM
OUT = CP.RESULTS

MODELS = {
    "genos": CP.GENOS,
    "hyena_zeroshot": CP.HYENA_ZEROSHOT,
    "jepa_retrain": CP.JEPA_RETRAIN,
    "caduceus": CP.CADUCEUS,
    "ntv3": CP.NTV3,
}
CHUNK = 131072
RANDOM_INIT_MODELS = ("hyena_zeroshot", "caduceus", "ntv3", "genos")
# HyenaDNA-JEPA has no random-init arm: with random weights it is random HyenaDNA.
EOD_ID = 12  # Genos <EOD>, as in 2_distorted_queries/sharded_embed.py; checked against the tokenizer


def random_init(name, path, seed):
    """The checkpoint's architecture built from its config with the model's own weight initialisation."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM

    auto = AutoModelForMaskedLM if name in ("caduceus", "ntv3") else AutoModel
    torch.manual_seed(seed)
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if name == "genos":
        # as the pretrained Genos is run (sharded_embed.py): sdpa attention, bf16. Initialised in fp32, then cast
        model = auto.from_config(cfg, trust_remote_code=True, attn_implementation="sdpa").to(torch.bfloat16)
        trained = dict(auto.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16).named_parameters())
    else:
        model = auto.from_config(cfg, trust_remote_code=True)
        trained = dict(auto.from_pretrained(path, trust_remote_code=True).named_parameters())
    n = same = 0
    for k, v in model.named_parameters():
        if k in trained and trained[k].shape == v.shape:
            n += 1
            same += bool(torch.equal(v.detach().cpu().float(), trained[k].detach().cpu().float()))
    print(f"{name} random init (seed {seed}): {same}/{n} parameter tensors equal to the checkpoint", flush=True)
    if n == 0 or same > 0.1 * n:
        raise SystemExit("random init left the checkpoint's weights in place, or matched no parameter names")
    del trained
    return model.eval().cuda()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument(
        "--n-windows",
        type=int,
        default=2000,
        help="windows to draw, stratified by chromosome; 0 = every window in the list",
    )
    p.add_argument("--max-n-frac", type=float, default=0.02, help="drop windows more than this fraction unresolved")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--pool",
        choices=("mean", "last", "eod"),
        default="mean",
        help="last = last real (non-pad) token's hidden state; eod (Genos only) = append <EOD> and keep its state "
        "(--out) AND the mean over the bases (--out-mean), from one pass: Genos is causal, so the bases' states do "
        "not see the <EOD>",
    )
    p.add_argument("--out", default="")
    p.add_argument("--out-mean", default="", help="--pool eod: where the mean over the bases goes")
    p.add_argument(
        "--check-stored",
        nargs="*",
        default=[],
        metavar="FILE",
        help="before embedding, run the PRETRAINED model through this exact code on 3 windows and stop unless it "
        "reproduces these stored files (cosine >= 0.999); with --pool eod give the <EOD> file, then the mean file",
    )
    p.add_argument(
        "--random-init",
        type=int,
        default=None,
        metavar="SEED",
        help="same architecture with freshly initialised weights (the model's own initialisation, seeded)",
    )
    return p.parse_args()


def sample_windows(chrom, starts, k, rng):
    """Stratified by chromosome, proportional to how many windows each has."""
    picks = []
    for c in np.unique(chrom):
        idx = np.flatnonzero(chrom == c)
        take = max(1, int(round(k * len(idx) / len(chrom))))
        picks.append(rng.choice(idx, size=min(take, len(idx)), replace=False))
    return np.sort(np.concatenate(picks))


def load_reference(chrom, starts, idx, max_n_frac):
    import pyfaidx

    seqs, kept, handles = [], [], {}
    for i in idx:
        c, s = int(chrom[i]), int(starts[i])
        if c not in handles:
            handles[c] = pyfaidx.Fasta(str(FASTA / f"chr{c}.fa"))
        seq = str(handles[c][f"chr{c}"][s - 1 : s - 1 + CHUNK]).upper()
        if len(seq) < CHUNK:
            continue
        n_frac = seq.count("N") / len(seq)
        if n_frac > max_n_frac:
            continue
        seqs.append(seq)
        kept.append((c, (s - 1) // CHUNK, s, round(n_frac, 4)))
    return seqs, kept


def load_model(name, random_init_seed=None):
    """(model on the GPU, tokenizer) for one of MODELS, loaded as the stored embeddings were made."""
    import torch
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    path = MODELS[name]
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    def backbone_diff(m):
        base = AutoModel.from_pretrained(MODELS["hyena_zeroshot"], trust_remote_code=True).state_dict()
        mine = m.state_dict()
        n = changed = 0
        for k, v in base.items():
            if k not in mine or mine[k].shape != v.shape:
                continue
            n += 1
            if not torch.equal(v.detach().cpu().to(torch.bfloat16), mine[k].detach().cpu().to(torch.bfloat16)):
                changed += 1
        return n, changed

    if random_init_seed is not None:
        if name not in RANDOM_INIT_MODELS:
            raise SystemExit(f"--random-init supports {RANDOM_INIT_MODELS}, not {name}")
        model = random_init(name, path, random_init_seed)
    elif name == "genos":
        model = (
            AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa")
            .eval()
            .cuda()
        )
    elif name == "jepa_retrain":
        model = AutoModel.from_pretrained(path, trust_remote_code=True).eval().cuda()
        n, changed = backbone_diff(model)
        print(f"{name}: {changed}/{n} backbone tensors differ from {path}", flush=True)
        if changed == 0:
            raise SystemExit("jepa load changed NOTHING -- silent no-op, ")
    elif name in ("caduceus", "ntv3"):
        # masked-LM checkpoints: hidden states must be requested explicitly
        model = AutoModelForMaskedLM.from_pretrained(path, trust_remote_code=True).eval().cuda()
    else:
        # HyenaDNA's custom code takes neither argument; load it as the stored embeddings were made
        model = AutoModel.from_pretrained(path, trust_remote_code=True).eval().cuda()
    n_par = sum(p.numel() for p in model.parameters())
    # HyenaDNA's config calls the width d_model, Mixtral's calls it hidden_size
    width = getattr(model.config, "hidden_size", getattr(model.config, "d_model", "?"))
    print(f"{name}: {n_par / 1e9:.2f}B parameters, hidden {width}", flush=True)
    return model, tok


def check_stored(name, pool, files, seqs, kept, n=3, tol=0.999):
    """Re-embed n windows with the pretrained model; stop unless each matches its stored embedding."""
    import torch

    model, tok = load_model(name)
    stored = [np.load(f, allow_pickle=True) for f in files]
    for j in np.linspace(0, len(seqs) - 1, n).astype(int):
        c, s = int(kept[j][0]), int(kept[j][2])
        got = embed(model, tok, name, [seqs[j]], pool)
        got = got if isinstance(got, tuple) else (got,)
        if len(got) != len(stored):
            raise SystemExit(f"--check-stored: pool {pool} makes {len(got)} embeddings, {len(stored)} files given")
        for f, z, v in zip(files, stored, got):
            row = np.flatnonzero((z["chrom"].astype(int) == c) & (z["chunk_start"].astype(int) == s))
            if len(row) != 1:
                raise SystemExit(f"--check-stored: chr{c}:{s:,} not (once) in {f}")
            w = z["emb"][row[0]].astype(np.float64)
            v = v[0].astype(np.float64)
            cos = float(v @ w / (np.linalg.norm(v) * np.linalg.norm(w)))
            print(f"  check chr{c}:{s:,} vs {Path(f).name}: cosine {cos:.6f}", flush=True)
            if cos < tol:
                raise SystemExit(f"this code does not reproduce {f} (cosine {cos:.6f} < {tol})")
    del model
    torch.cuda.empty_cache()
    print("stored pretrained embeddings reproduced", flush=True)


def embed(model, tok, name, batch, pool, ignore_id=None):
    """Pooled final hidden states (len(batch), hidden) of a list of sequences; ignore_id tokens left out."""
    import torch

    if pool == "eod" and name != "genos":
        raise SystemExit("--pool eod is for Genos only")
    if name == "genos":
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False, return_attention_mask=True)
        if pool == "eod":  # as sharded_embed.py --append-eod; batch size 1, so no padding sits before the <EOD>
            if len(batch) != 1:
                raise SystemExit("--pool eod needs --batch-size 1")
            if tok.convert_tokens_to_ids("<EOD>") != EOD_ID:
                raise SystemExit(f"Genos <EOD> id is {tok.convert_tokens_to_ids('<EOD>')}, expected {EOD_ID}")
            col = torch.full((1, 1), EOD_ID, dtype=enc["input_ids"].dtype)
            enc = dict(
                input_ids=torch.cat([enc["input_ids"], col], 1),
                attention_mask=torch.cat([enc["attention_mask"], torch.ones_like(col)], 1),
            )
    else:
        enc = tok(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=160002, return_attention_mask=True
        )
    ids = enc["input_ids"].cuda()
    am = enc.get("attention_mask")
    am = (ids != tok.pad_token_id).long() if am is None else am.cuda()
    if ignore_id is not None:
        am = am * (ids != ignore_id).long()
    with torch.no_grad():
        if name == "genos":
            o = model(input_ids=ids, attention_mask=am, use_cache=False)
            hs = (o.last_hidden_state if hasattr(o, "last_hidden_state") else o[0]).float()
        elif name in ("caduceus", "ntv3"):
            o = model(input_ids=ids, output_hidden_states=True)
            # NTv3 returns a plain dict, not a ModelOutput
            if isinstance(o, dict):
                hs = o.get("last_hidden_state")
                if hs is None:
                    hs = o["hidden_states"][-1]
            else:
                hs = getattr(o, "last_hidden_state", None)
                if hs is None:
                    hs = o.hidden_states[-1]
            hs = hs.float()
        else:
            o = model(input_ids=ids)
            hs = (o.last_hidden_state if hasattr(o, "last_hidden_state") else o[0]).float()
        if pool == "eod":  # (the <EOD> state, the mean over every position but the <EOD>), as sharded_embed.pool_eod
            return hs[:, -1].cpu().numpy(), hs[:, :-1].mean(1).cpu().numpy()
        if pool == "mean":
            m = am.unsqueeze(-1).float()
            pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            last_idx = am.sum(1) - 1
            pooled = hs[torch.arange(hs.size(0), device=hs.device), last_idx]
    return pooled.cpu().numpy()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    t = np.load(WINDOWS_22CHROM, allow_pickle=True)
    chrom, starts = t["chrom"].astype(int), t["chunk_start"].astype(int)
    idx = np.arange(len(chrom)) if args.n_windows == 0 else sample_windows(chrom, starts, args.n_windows, rng)
    print(f"{len(idx):,} windows sampled of {len(chrom):,}", flush=True)

    t0 = time.time()
    seqs, kept = load_reference(chrom, starts, idx, args.max_n_frac)
    print(f"{len(seqs):,} windows kept after the N filter " f"[{time.time() - t0:.0f}s]", flush=True)

    if args.pool == "eod" and not args.out_mean:
        raise SystemExit("--pool eod writes two files: give --out (the <EOD> state) and --out-mean")
    if args.check_stored:
        check_stored(args.model, args.pool, args.check_stored, seqs, kept)
    model, tok = load_model(args.model, args.random_init)
    print(f"pool={args.pool}", flush=True)

    out, out_mean, t0 = [], [], time.time()
    for i in range(0, len(seqs), args.batch_size):
        pooled = embed(model, tok, args.model, seqs[i : i + args.batch_size], args.pool)
        if args.pool == "eod":
            pooled, mean = pooled
            out_mean.append(mean)
        out.append(pooled)
        done = min(i + args.batch_size, len(seqs))
        el = time.time() - t0
        print(
            f"  {done}/{len(seqs)}  [{el:.0f}s, {el / done:.2f} s/window, "
            f"eta {(len(seqs) - done) * el / done / 60:.0f} min]",
            flush=True,
        )

    kept = np.array(kept)
    dest = Path(args.out) if args.out else OUT / f"refwin_{args.model}.npz"
    files = [(dest, np.concatenate(out), "last" if args.pool == "eod" else args.pool)]
    if args.pool == "eod":
        files.append((Path(args.out_mean), np.concatenate(out_mean), "mean"))
    for path, E, pool in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            emb=E,
            chrom=kept[:, 0].astype(int),
            chunk_id=kept[:, 1].astype(int),
            chunk_start=kept[:, 2].astype(int),
            n_frac=kept[:, 3],
            model=args.model,
            pool=pool,
            random_init=-1 if args.random_init is None else args.random_init,
        )
        U = E / np.linalg.norm(E, axis=1, keepdims=True)
        pairs = np.random.default_rng(0).integers(0, len(U), (20000, 2))
        cos = np.mean((U[pairs[:, 0]] * U[pairs[:, 1]]).sum(1))
        print(f"{pool}: mean cosine between random pairs of windows {cos:.6f}; {E.shape} -> {path}", flush=True)


if __name__ == "__main__":
    main()
