import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

PROJECT = Path(os.environ.get("CR_PROJECT", REPO.parent))
OUT = Path(os.environ.get("CR_OUT", REPO / "outputs"))
MODELS = Path(os.environ.get("CR_MODELS", PROJECT.parent))

# DATA
FASTA = PROJECT / "fasta"  # GRCh38 chr1.fa .. chr22.fa
HAPS = PROJECT / "haplotype_sequences_all"  # chunk_<cid>_haplotypes.npz, 11,593 people, SNV-only
WINDOWS_22CHROM = (
    PROJECT / "data/ml/multichr/allsnp/chunk_windows_22chrom.npz"
)  # 18,282 windows; producer not in this repo
RMSK = PROJECT / "data/annotation/rmsk.txt.gz"  # UCSC hg38 RepeatMasker
SEGDUP = PROJECT / "data/genomicSuperDups_hg38.txt.gz"  # UCSC hg38 segmental duplications
BENCH_RAW = PROJECT / "data/benchmarks"  # downloaded benchmark files, setup/fetch_benchmarks.sh

# MODELS
HYENA_ZEROSHOT = str(MODELS / "hyenadna-medium-160k-seqlen-hf")  # public HyenaDNA medium-160k
NTV3 = str(MODELS / "NTv3_100M_pre")
GENOS = str(MODELS / "genos-1.2b")
CADUCEUS = str(
    PROJECT / "checkpoints/caduceus_ps_131k_local"
)  # local copy of the model repo, patched by setup/patch_caduceus.py

JEPA_RETRAIN = str(os.environ.get("CR_JEPA_RETRAIN", MODELS / "hyenadna-jepa-131k"))
JEPA_RETRAIN_TAG = "jepa131k_s4000_all"  # sharded run dir and refwin_* stem: the results are named by it

# EXTERNAL TOOLS
BLASTN = os.environ.get("CR_BLASTN") or shutil.which("blastn") or "blastn"
MAKEBLASTDB = os.environ.get("CR_MAKEBLASTDB") or shutil.which("makeblastdb") or "makeblastdb"
TRF = os.environ.get("CR_TRF") or shutil.which("trf") or "trf"

# OUTPUTS
RESULTS = Path(os.environ.get("CR_RESULTS", OUT / "results"))  # every .json/.npz/.csv result
FIGURES = OUT / "figures"
BLAST_WORK = OUT / "data/blast22"  # blast db, hit tables, distorted query FASTA
BLAST_WORK_PATIENT = OUT / "data/blast22_patient"
TANDEM_TRACK = OUT / "data/ml/multichr/allsnp/window_tandem_repeats.npz"  # build_tandem_repeat_track.py
WINDOW_TRACKS = TANDEM_TRACK.parent / "window_tracks_22chr.npz"  # build_window_tracks_22chr.py
BENCH = OUT / "data/benchmarks"  # prepared benchmark tasks and their embeddings (stage 6)

REFWIN_INDEX = RESULTS / "refwin_hyena_zeroshot_full.npz"  # window-set anchor (chrom, chunk_start)

_OUT_DIRS = (RESULTS, FIGURES, BLAST_WORK, BLAST_WORK_PATIENT, TANDEM_TRACK.parent, BENCH)


SUFFIX = os.environ.get("CR_SUFFIX", "")
_EXTS = {".png", ".pdf", ".json", ".csv", ".tex", ".npz", ".txt", ".md"}


def tagged(path) -> Path:
    """path with CR_SUFFIX inserted before its extension (appended if none); unchanged when unset."""
    p = Path(path)
    if not SUFFIX:
        return p
    if p.suffix in _EXTS:
        return p.with_name(p.stem + SUFFIX + p.suffix)
    return p.with_name(p.name + SUFFIX)


def make_output_dirs() -> None:
    for d in _OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)


try:
    make_output_dirs()
except OSError:  # read-only checkout: scripts that write will fail on their own
    pass


def _report() -> None:
    for k, v in sorted(globals().items()):
        if k.isupper() and not k.startswith("_") and (v is None or isinstance(v, (str, Path, int))):
            print(f"{k:20s} {v}")


if __name__ == "__main__":
    _report()
