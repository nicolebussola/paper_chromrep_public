"""Embed every reference window, distorted query and person in parallel shards; merge the shards."""

import pathlib as _cr_pl
import sys as _cr_sys  # bootstrap: make `chromrep` importable as `python <stage>/x.py`

_cr_sys.path.insert(0, str(_cr_pl.Path(__file__).resolve().parents[1]))
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from chromrep import paths as CP  # noqa: E402  every path lives in chromrep/paths.py
from chromrep.configs import SHARDED_POOLS  # noqa: E402

G = CP.RESULTS
OUT = G / "genos"
FASTA = CP.FASTA
CKPT = CP.GENOS
WINDOWS = G / "refwin_hyena_zeroshot_full.npz"
CHUNK = 131072
SCATTER = {3: 0.01, 4: 0.03, 5: 0.1}  # scatter_q{k}.fa -> fraction
HAPCACHE = G / "hapcache"  # five people's hap1, shared by every model; hapcache_hap2 with --hap 2
HAP = 1  # which haplotype the people's items read (--hap)
PATSIZES = [4096, 16384, 65536, 126976]  # the probes' 3 / 12.5 / 50 / 97%
EOD_ID = 12  # Genos <EOD>; checked against the tokenizer in load()
# pool name -> refwin_<tag><suffix>_full.npz written by export_legacy
EXPORT_SUFFIX = {"mean": "", "last": "_lasttoken"}
# (checkpoint, {pool: stored reference file}) each model must reproduce
FINAL_ONLY = {
    # the public checkpoint, as in the paper
    "hyena_zeroshot": (
        CP.HYENA_ZEROSHOT,
        {"mean": "refwin_hyena_zeroshot_full.npz", "last": "refwin_hyena_zeroshot_lasttoken_full.npz"},
    ),
    "caduceus": (CP.CADUCEUS, {"mean": "refwin_caduceus_full.npz"}),
    "ntv3": (CP.NTV3, {"mean": "refwin_ntv3_full.npz"}),
}

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shift_pair_probe import PatientChunks  # noqa: E402  (also used by cache mode)


def queries():
    z = np.load(WINDOWS, allow_pickle=True)
    rc, rs = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
    nxt = {}
    for c in np.unique(rc):
        idx = np.flatnonzero(rc == c)
        pos = {int(s): i for i, s in zip(idx, rs[idx])}
        for i in idx:
            k = pos.get(int(rs[i]) + CHUNK)
            if k is not None:
                nxt[int(i)] = int(k)
    rng = np.random.default_rng(23)  # the probes' window draw
    sel = []
    for c in np.unique(rc):
        pool = np.array([i for i in np.flatnonzero(rc == c) if i in nxt])
        sel.extend(rng.choice(pool, min(100, len(pool)), replace=False).tolist())
    return rc, rs, np.array(sorted(sel))


def patients():
    """The five people the probes used: seed 11, sorted, of 11,593."""
    return np.sort(np.random.default_rng(11).choice(11593, 5, replace=False)).tolist()


def patdist_items():
    """Shifts and truncations on the five people's hap1, on the reference arm's grid; one name per person."""
    rc, rs, sel = queries()
    out = []
    for pid in patients():
        for sh in PATSIZES:
            out += [
                ("patdist", f"patdist_shift_{sh}_{pid}", int(i), ("pat", int(rc[i]), pid, int(rs[i]) - 1 + sh, CHUNK))
                for i in sel
            ]
        for L in PATSIZES:  # keep the last L bases: the start is missing
            out += [
                (
                    "patdist",
                    f"patdist_keeplast_{L}_{pid}",
                    int(i),
                    ("pat", int(rc[i]), pid, int(rs[i]) - 1 + CHUNK - L, L),
                )
                for i in sel
            ]
        for L in PATSIZES:  # keep the first L bases: the end is missing
            out += [
                ("patdist", f"patdist_keepfirst_{L}_{pid}", int(i), ("pat", int(rc[i]), pid, int(rs[i]) - 1, L))
                for i in sel
            ]
    return out


def patdist_align_items():
    """The 114,688 bp truncation (12.5% removed) the patient grid missed."""
    rc, rs, sel = queries()
    out = []
    for pid in patients():
        L = CHUNK - 16384  # 114,688: 12.5% removed
        out += [
            ("patdist", f"patdist_keeplast_{L}_{pid}", int(i), ("pat", int(rc[i]), pid, int(rs[i]) - 1 + CHUNK - L, L))
            for i in sel
        ]
        out += [
            ("patdist", f"patdist_keepfirst_{L}_{pid}", int(i), ("pat", int(rc[i]), pid, int(rs[i]) - 1, L))
            for i in sel
        ]
    return out


def patient_items():
    """The five people's undistorted hap1 (or hap2) at the 2,200 query windows, named as the full run names them."""
    rc, rs, sel = queries()
    out = []
    stem = "patient" if HAP == 1 else f"patient_hap{HAP}"
    for p in patients():
        out += [("patient", f"{stem}_{p}", int(i), ("pat", int(rc[i]), p, int(rs[i]) - 1)) for i in sel]
    return out


def items(extra=False, stage2=False, stage3=False, patdist=False, patdist2=False, patient=False):
    """(group, name, window index or -1, spec) for every sequence, fixed order; extra=True: later additions only."""
    if patient:  # only the five people's windows
        return patient_items()
    if patdist2:  # the 114,688 truncation pair on real haplotypes
        return patdist_align_items()
    if patdist:  # shift and truncation on real haplotypes
        return patdist_items()
    rc, rs, sel = queries()
    if stage3:  # block shuffles, queries regenerated by blockshuffle_queries.py
        out = []
        for arm in ("start", "end"):
            for N in (4096, 16384, 65536, 126976):
                out += [("shuffle", f"shuf{arm}_{N}", int(i), ("blk", arm, N, f"{arm}{N}_{int(i)}")) for i in sel]
        return out
    if stage2:
        return [("scatter", "scatter_6", int(i), ("fa", 6, f"s6_{int(i)}")) for i in sel]  # 30% scrambled
    if extra:
        out = [
            ("ctl", "shift_0", int(i), ("ref", int(rc[i]), int(rs[i]) - 1, CHUNK)) for i in sel[::22]
        ]  # 100-window identical-framing control
        for sh in (65536, 126976):
            out += [("shift", f"shift_{sh}", int(i), ("ref", int(rc[i]), int(rs[i]) - 1 + sh, CHUNK)) for i in sel]
        for L in (65536, 4096):
            out += [("trunc", f"keeplast_{L}", int(i), ("ref", int(rc[i]), int(rs[i]) - 1 + CHUNK - L, L)) for i in sel]
        for L in (114688, 65536, 4096):
            out += [("trunc", f"keepfirst_{L}", int(i), ("ref", int(rc[i]), int(rs[i]) - 1, L)) for i in sel]
        return out
    out = [("db", "db", int(i), ("ref", int(rc[i]), int(rs[i]) - 1, CHUNK)) for i in range(len(rc))]
    for sh in (4096, 16384):
        out += [("shift", f"shift_{sh}", int(i), ("ref", int(rc[i]), int(rs[i]) - 1 + sh, CHUNK)) for i in sel]
    for L in (126976, 114688):
        out += [("trunc", f"keeplast_{L}", int(i), ("ref", int(rc[i]), int(rs[i]) - 1 + CHUNK - L, L)) for i in sel]
    out += [("trunc", "keepfirst_126976", int(i), ("ref", int(rc[i]), int(rs[i]) - 1, 126976)) for i in sel]
    for k in SCATTER:
        out += [("scatter", f"scatter_{k}", int(i), ("fa", k, f"s{k}_{int(i)}")) for i in sel]
    out += patient_items()
    return out


class Source:
    def __init__(self):
        import pyfaidx

        self.fx, self.fa = pyfaidx, {}
        self.handles, self.pc, self.hc = {}, None, None

    def ref(self, c, s0, L):
        if c not in self.handles:
            self.handles[c] = self.fx.Fasta(str(FASTA / f"chr{c}.fa"))
        return str(self.handles[c][f"chr{c}"][s0 : s0 + L]).upper()

    def block(self, arm, N, rid):
        key = (arm, N)
        if key not in self.fa:
            d, name, buf = {}, None, []
            for line in open(CP.BLAST_WORK / f"blockshuf_{arm}_{N}.fa"):
                if line.startswith(">"):
                    if name:
                        d[name] = "".join(buf)
                    name, buf = line[1:].strip(), []
                else:
                    buf.append(line.strip())
            d[name] = "".join(buf)
            self.fa[key] = d
        return self.fa[key].get(rid)

    def scatter(self, k, rid):
        if k not in self.fa:
            d, name, buf = {}, None, []
            for line in open(CP.BLAST_WORK / f"scatter_q{k}.fa"):
                if line.startswith(">"):
                    if name:
                        d[name] = "".join(buf)
                    name, buf = line[1:].strip(), []
                else:
                    buf.append(line.strip())
            d[name] = "".join(buf)
            self.fa[k] = d
        return self.fa[k].get(rid)

    def patient(self, c, p, s0, L=CHUNK):
        """Real haplotype HAP of person p, L bases from s0, stitched across chunk edges; from the cache if present."""
        if (self.hc is not None and c in self.hc) or (HAPCACHE / f"chr{c}.npz").exists():
            return self.cached(c, p, s0, L)
        if self.pc is None:
            self.pc = PatientChunks(CP.HAPS, patients(), hap=HAP)
        return self.pc.seq_at(c, p, s0, L)

    def cached(self, c, p, s0, L):
        if self.hc is None:
            self.hc = {}
        if c not in self.hc:
            z = np.load(HAPCACHE / f"chr{c}.npz", allow_pickle=True)
            self.hc[c] = {(int(a), int(b)): str(v) for a, b, v in zip(z["patient"], z["chunk_id"], z["seq"])}
        cid0, cid1 = s0 // CHUNK, (s0 + L - 1) // CHUNK
        parts = []
        for cid in range(cid0, cid1 + 1):
            v = self.hc[c].get((p, cid))
            if v is None:
                return None
            parts.append(v)
        sub = "".join(parts)[s0 - cid0 * CHUNK :][:L]
        return sub.upper() if len(sub) == L else None

    def get(self, spec):
        kind = spec[0]
        if kind == "ref":
            return self.ref(*spec[1:])
        if kind == "fa":
            return self.scatter(*spec[1:])
        if kind == "blk":
            return self.block(*spec[1:])
        if kind == "pat":
            return self.patient(*spec[1:])
        raise ValueError(f"unknown item kind {kind!r}")


def build_cache(chrom):
    """Cache the five people's haplotype HAP at one chromosome's query chunks and their right neighbours."""
    rc, rs, sel = queries()
    pats = patients()
    want = sorted({(int(rs[i]) - 1) // CHUNK + d for i in sel if int(rc[i]) == chrom for d in (0, 1)})
    HAPCACHE.mkdir(parents=True, exist_ok=True)
    dest = HAPCACHE / f"chr{chrom}.npz"
    if dest.exists():
        print(f"{dest.name} exists, nothing to do", flush=True)
        return
    pc = PatientChunks(CP.HAPS, pats, hap=HAP)
    pid, cid, seq, t0, miss = [], [], [], time.time(), 0
    for n, k in enumerate(want):
        for q in pats:
            v = pc.seq_at(chrom, q, k * CHUNK, CHUNK)
            if v is None:
                miss += 1
                continue
            pid.append(q)
            cid.append(k)
            seq.append(v)
        pc._cache.clear()  # one chunk at a time; the array is 1.1 GB
        if (n + 1) % 20 == 0:
            el = time.time() - t0
            print(
                f"  {n + 1}/{len(want)} chunks [{el:.0f}s, eta " f"{(len(want) - n - 1) * el / (n + 1) / 60:.0f} min]",
                flush=True,
            )
    np.savez_compressed(dest, patient=np.array(pid), chunk_id=np.array(cid), seq=np.array(seq), chrom=chrom)
    print(f"chr{chrom}: {len(want):,} chunks -> {len(seq):,} sequences " f"({miss} unavailable) -> {dest}", flush=True)


def load_final_only(name):
    """HyenaDNA, Caduceus or NTv3 as embed_reference_windows.py runs them; embed(seq) -> final (mean, last)."""
    import torch
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    path = FINAL_ONLY[name][0]
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if name in ("caduceus", "ntv3"):
        model = AutoModelForMaskedLM.from_pretrained(path, trust_remote_code=True).eval().cuda()
    else:
        model = AutoModel.from_pretrained(path, trust_remote_code=True).eval().cuda()

    def embed(seq):
        enc = tok(
            [seq], return_tensors="pt", padding=True, truncation=True, max_length=160002, return_attention_mask=True
        )
        ids = enc["input_ids"].cuda()
        am = enc.get("attention_mask")
        am = (ids != tok.pad_token_id).long() if am is None else am.cuda()
        with torch.no_grad():
            if name in ("caduceus", "ntv3"):
                o = model(input_ids=ids, output_hidden_states=True)
                if isinstance(o, dict):  # NTv3 returns a plain dict
                    hs = o.get("last_hidden_state")
                    if hs is None:
                        hs = o["hidden_states"][-1]
                else:
                    hs = getattr(o, "last_hidden_state", None)
                    if hs is None:
                        hs = o.hidden_states[-1]
            else:
                o = model(input_ids=ids)
                hs = o.last_hidden_state if hasattr(o, "last_hidden_state") else o[0]
            hs = hs.float()
            m = am.unsqueeze(-1).float()
            mean = (hs * m).sum(1) / m.sum(1).clamp(min=1)
            last = hs[torch.arange(hs.size(0), device=hs.device), am.sum(1) - 1]
        return mean.cpu().numpy(), last.cpu().numpy()

    return embed


def check_reference(name, embed, n=3, tol=0.999):
    """Re-embed n stored reference windows; stop unless every one matches."""
    z = np.load(WINDOWS, allow_pickle=True)
    rc, rs = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
    src = Source()
    for pool, fn in FINAL_ONLY[name][1].items():
        ref = np.load(G / fn, allow_pickle=True)
        at = {
            (int(c), int(b)): k
            for k, (c, b) in enumerate(zip(ref["chrom"].astype(int), ref["chunk_start"].astype(np.int64)))
        }
        have = [i for i in range(len(rc)) if (int(rc[i]), int(rs[i])) in at]
        for i in [have[k] for k in np.linspace(0, len(have) - 1, n).astype(int)]:
            seq = src.ref(int(rc[i]), int(rs[i]) - 1, CHUNK)
            v = embed(seq)[0 if pool == "mean" else 1][0]
            w = ref["emb"][at[(int(rc[i]), int(rs[i]))]].astype(np.float32)
            cos = float(v @ w / np.linalg.norm(v) / np.linalg.norm(w))
            print(f"  check {pool} chr{rc[i]}:{rs[i]:,} vs {fn}: cosine {cos:.6f}", flush=True)
            if not cos >= tol:  # also stops on NaN
                raise SystemExit(
                    f"{name} {pool} does not reproduce {fn} (cosine {cos:.6f}); "
                    "the people would not be in the reference's space"
                )


def load(a):
    """embed(seq) -> (mean, last), each (layers, width); with --append-eod also the final base (see pool_eod)."""
    eod = getattr(a, "append_eod", False)
    if eod and a.model != "genos":
        raise SystemExit("--append-eod is for --model genos only")
    if a.model in FINAL_ONLY:
        embed = load_final_only(a.model)
        check_reference(a.model, embed)
        return embed
    import torch
    from transformers import AutoModel, AutoTokenizer

    if a.model == "genos":
        tok = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)
        model = (
            AutoModel.from_pretrained(CKPT, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa")
            .eval()
            .cuda()
        )

        if eod:
            got = tok.convert_tokens_to_ids("<EOD>")
            assert got == EOD_ID, f"Genos <EOD> id is {got}, expected {EOD_ID}"
            print(f"genos: appending <EOD> (id {EOD_ID}) to every input", flush=True)

            def encode(s):
                e = tok([s], return_tensors="pt", add_special_tokens=False, return_attention_mask=True)
                ids, am = e["input_ids"], e["attention_mask"]
                ids = torch.cat([ids, torch.full((ids.shape[0], 1), EOD_ID, dtype=ids.dtype)], 1)
                am = torch.cat([am, torch.ones((am.shape[0], 1), dtype=am.dtype)], 1)
                return dict(input_ids=ids.cuda(), attention_mask=am.cuda(), use_cache=False)

            return every_layer(model, encode, append_eod=True)

        def encode(s):
            e = tok([s], return_tensors="pt", add_special_tokens=False, return_attention_mask=True)
            return dict(input_ids=e["input_ids"].cuda(), attention_mask=e["attention_mask"].cuda(), use_cache=False)

        return every_layer(model, encode)
    base = CP.HYENA_ZEROSHOT
    # the retrain is HyenaDNA-medium-160k with retrained weights, published as an ordinary HF folder
    model = AutoModel.from_pretrained(a.ckpt, trust_remote_code=True).eval().cuda()
    ref = AutoModel.from_pretrained(base, trust_remote_code=True).state_dict()
    mine = model.state_dict()
    changed = sum(
        1
        for k, v in ref.items()
        if k in mine
        and mine[k].shape == v.shape
        and not torch.equal(v.cpu().to(torch.bfloat16), mine[k].detach().cpu().to(torch.bfloat16))
    )
    print(f"jepa: {changed} backbone tensors differ from the zero-shot base", flush=True)
    if changed == 0:
        raise SystemExit("JEPA checkpoint changed nothing -- silent no-op")
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)

    def encode(s):
        return dict(input_ids=tok([s], return_tensors="pt", truncation=True, max_length=160002)["input_ids"].cuda())

    return every_layer(model, encode)


def pool_eod(h):
    """One layer ending in an appended <EOD>: (mean without <EOD>, the <EOD> state, the final base state)."""
    return h[:-1].mean(0), h[-1], h[-2]


def every_layer(model, encode, append_eod=False):
    """Mean and last-token pooled hidden state after every layer; with append_eod also the final base."""
    import torch

    if append_eod:

        def embed(s):
            with torch.no_grad():
                o = model(**encode(s), output_hidden_states=True)
                # one fp32 layer at a time; clone() so the kept rows do not pin the whole fp32 layer
                per = [tuple(x.clone() for x in pool_eod(h[0].float())) for h in o.hidden_states]
                M, L, B = (torch.stack([p[j] for p in per]).cpu().numpy() for j in range(3))
            del o, per
            return M, L, B

        return embed

    def embed(s):
        with torch.no_grad():
            o = model(**encode(s), output_hidden_states=True)
            M = torch.stack([h[0].float().mean(0) for h in o.hidden_states]).cpu().numpy()
            L = torch.stack([h[0, -1].float() for h in o.hidden_states]).cpu().numpy()
        del o
        return M, L

    return embed


def run(a):
    todo = items(a.extra, a.stage2, a.stage3, a.patdist, a.patdist2, a.patient)[a.shard :: a.n_shards]
    dest = OUT / f"shard{a.shard:03d}of{a.n_shards:03d}.npz"
    if a.n_sub > 1:  # split one slow shard over several GPUs
        todo = todo[a.sub :: a.n_sub]
        dest = OUT / f"shard{a.shard:03d}of{a.n_shards:03d}_sub{a.sub}of{a.n_sub}.npz"
    if dest.exists():
        print(f"{dest.name} exists, nothing to do", flush=True)
        return
    print(f"shard {a.shard}/{a.n_shards}: {len(todo):,} sequences", flush=True)
    embed = load(a)
    src = Source()
    keys, M, L, ok, t0 = [], [], [], [], time.time()
    B = [] if getattr(a, "append_eod", False) else None  # final-base state, --append-eod only
    for n, (grp, name, i, spec) in enumerate(todo):
        s = src.get(spec)
        keys.append(f"{name}|{i}|")  # the trailing | keeps the keys of earlier runs
        if s is None or s.count("N") > 0.02 * len(s):
            ok.append(False)
            M.append(None)
            L.append(None)
            if B is not None:
                B.append(None)
            continue
        out = embed(s)
        M.append(out[0])
        L.append(out[1])
        if B is not None:
            B.append(out[2])
        ok.append(True)
        if (n + 1) % 25 == 0:
            el = time.time() - t0
            print(
                f"  {n + 1}/{len(todo)} [{el:.0f}s, {el / (n + 1):.2f} s/seq, "
                f"eta {(len(todo) - n - 1) * el / (n + 1) / 60:.0f} min]",
                flush=True,
            )
    shape = next(x.shape for x in M if x is not None)
    fill = np.full(shape, np.nan, np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    extra = {} if B is None else {"base": np.stack([x if x is not None else fill for x in B])}
    np.savez(
        dest,
        keys=np.array(keys),
        ok=np.array(ok),
        mean=np.stack([x if x is not None else fill for x in M]),
        last=np.stack([x if x is not None else fill for x in L]),
        **extra,
    )
    print(f"-> {dest}", flush=True)


def merge(a):
    """Group the shards without holding them all in memory: index first, then fill one group at a time."""
    allk = items(a.extra, a.stage2, a.stage3, a.patdist, a.patdist2, a.patient)
    want = [f"{n}|{i}|" for _, n, i, _s in allk]
    where, shapes, pools = {}, None, None
    files = sorted(OUT.glob(f"shard*of{a.n_shards:03d}*.npz"))
    for f in files:
        z = np.load(f, mmap_mode="r")
        for j, k in enumerate(z["keys"]):
            if k in where:
                raise SystemExit(f"duplicate {k} in {f.name}")
            where[k] = (f, j)
        if shapes is None:  # one full read is enough for the shape
            shapes = z["mean"].shape[1:]
        # `base` exists only in --append-eod runs; every shard of a run must agree
        has = ("mean", "last", "base") if "base" in z.files else ("mean", "last")
        if pools is None:
            pools = has
        elif has != pools:
            raise SystemExit(f"{f.name} holds {has}, earlier shards {pools}: mixed runs in {OUT}")
    missing = [k for k in want if k not in where]
    if missing:
        raise SystemExit(f"{len(missing)} items missing, e.g. {missing[:3]}")
    print(f"{len(files)} shard files, {len(where):,} sequences, {shapes[0]} layers x {shapes[1]}", flush=True)

    # allocate every group, then fill them in one pass over the shards
    groups, slot = {}, {}
    for (grp, name, i, spec), k in zip(allk, want):
        rows = groups.setdefault(name, {"window": [], "keys": []})
        slot[k] = (name, len(rows["window"]))
        rows["window"].append(i)
        rows["keys"].append(k)
    store = {}
    for name, rows in groups.items():
        n = len(rows["window"])
        store[name] = {
            "window": np.array(rows["window"]),
            "ok": np.zeros(n, bool),
            **{p: np.zeros((n, *shapes), np.float32) for p in pools},
        }
    for f in files:
        z = np.load(f)
        # pull each array out once: NpzFile re-reads the whole array on every index
        keys, zok = z["keys"], z["ok"]
        zp = {p: z[p] for p in pools}
        for j, k in enumerate(keys):
            name, r = slot[k]
            d = store[name]
            d["ok"][r] = bool(zok[j])
            for p in pools:
                d[p][r] = zp[p][j]
        del z, keys, zok, zp
        print(f"  read {f.name}", flush=True)
    for name, d in store.items():
        np.savez(OUT / f"{name}.npz", **d)
        print(f"{name}: {len(d['window']):,} ({d['ok'].sum():,} embedded)", flush=True)
    del store

    if not (a.extra or a.stage2 or a.stage3 or a.patdist or a.patdist2 or a.patient):
        export_legacy(a.tag)


def export_legacy(tag):
    """Write the final-layer paper poolings to refwin_{tag}{,_lasttoken}_full.npz and chord_records/."""
    z = np.load(WINDOWS, allow_pickle=True)
    rc, rs = z["chrom"].astype(int), z["chunk_start"].astype(np.int64)
    db = np.load(OUT / "db.npz")
    order = np.full(len(rc), -1, np.int64)
    for c in np.unique(rc):
        idx = np.flatnonzero(rc == c)
        order[idx[np.argsort(rs[idx])]] = np.arange(len(idx))
    (G / "chord_records").mkdir(exist_ok=True)
    for pool in SHARDED_POOLS[tag]:
        suf = EXPORT_SUFFIX[pool]
        E = db[pool][:, -1].astype(np.float32)
        np.savez_compressed(
            G / f"refwin_{tag}{suf}_full.npz",
            emb=E,
            chrom=rc,
            chunk_id=z["chunk_id"],
            chunk_start=rs,
            n_frac=z["n_frac"],
            model=tag,
            pool=pool,
        )
        U = E / np.linalg.norm(E, axis=1, keepdims=True)
        rec = {"database_chrom": rc, "database_order": order}
        for f in sorted(OUT.glob("*.npz")):
            if f.stem == "db" or f.stem.startswith("shard") or f.stem.startswith(("hla", "patient", "patdist")):
                continue
            q = np.load(f)
            ok = q["ok"]
            Q = q[pool][ok, -1].astype(np.float32)
            Q /= np.linalg.norm(Q, axis=1, keepdims=True)
            rec[f"{f.stem}_q"] = q["window"][ok]
            rec[f"{f.stem}_best"] = (Q @ U.T).argmax(1)
        np.savez_compressed(G / "chord_records" / f"{tag}_{pool}.npz", **rec)
        print(f"exported refwin_{tag}{suf}_full.npz and chord_records/{tag}_{pool}.npz", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "merge", "count", "cache"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=24)
    ap.add_argument("--model", choices=("genos", "jepa", *FINAL_ONLY), default="genos")
    ap.add_argument("--extra", action="store_true", help="only the later conditions")
    ap.add_argument("--stage2", action="store_true", help="only the 30% scatter shuffle")
    ap.add_argument("--stage3", action="store_true", help="only the block shuffles")
    ap.add_argument(
        "--patdist", action="store_true", help="only shift and truncation on the five people's real haplotypes"
    )
    ap.add_argument(
        "--patdist2", action="store_true", help="only the 114,688 truncation pair missing from the patient grid"
    )
    ap.add_argument("--patient", action="store_true", help="only the five people's undistorted windows")
    ap.add_argument(
        "--hap", type=int, choices=(1, 2), default=1, help="the people's haplotype; 2 only with --patient or cache"
    )
    ap.add_argument("--chrom", type=int, default=0, help="cache mode: which chromosome")
    ap.add_argument("--sub", type=int, default=0)
    ap.add_argument("--n-sub", type=int, default=1)
    ap.add_argument("--ckpt", default="", help="jepa: the HyenaDNA-JEPA Hugging Face folder")
    ap.add_argument("--tag", default="genos", help="output directory under results")
    ap.add_argument(
        "--append-eod",
        action="store_true",
        help="genos only: append <EOD> (id 12); last = the <EOD> state, mean excludes it, "
        "and the final base's state is kept as `base`",
    )
    a = ap.parse_args()
    if a.append_eod and a.model != "genos":
        ap.error("--append-eod is for --model genos only")
    OUT = G / a.tag
    if a.hap != 1:
        if not (a.patient or a.mode == "cache"):
            ap.error("--hap 2 is for --patient runs and cache mode only")
        HAP, HAPCACHE = a.hap, G / f"hapcache_hap{a.hap}"
    if a.mode == "cache":
        build_cache(a.chrom or int(sys.argv[sys.argv.index("--chrom") + 1]))
    elif a.mode == "count":
        from collections import Counter

        print(Counter(n for _, n, _, _ in items(a.extra, a.stage2, a.stage3, a.patdist, a.patdist2, a.patient)))
    else:
        (run if a.mode == "run" else merge)(a)
