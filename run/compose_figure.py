"""Assemble panel images into one lettered paper figure ("/" starts a new row)."""

import argparse
from pathlib import Path

import numpy as np


def read_pdf(p, dpi):
    """First page of a PDF as RGB: PyMuPDF, else poppler's pdftoppm, else the panel's .png beside it (or None)."""
    try:
        import fitz  # PyMuPDF

        pix = fitz.open(p)[0].get_pixmap(dpi=dpi, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
    except ImportError:
        pass
    import shutil
    import subprocess
    import tempfile

    if shutil.which("pdftoppm"):  # poppler takes -png; xpdf's pdftoppm writes <root>-000001.ppm and has no -png
        from PIL import Image

        for flags in (["-png"], []):
            with tempfile.TemporaryDirectory() as d:
                cmd = ["pdftoppm", *flags, "-r", str(dpi), "-f", "1", "-l", "1", str(p), f"{d}/x"]
                if subprocess.run(cmd, capture_output=True).returncode == 0:
                    out = sorted(Path(d).glob("x*"))
                    if out:
                        return np.asarray(Image.open(out[0]).convert("RGB"))
    png = p.with_suffix(".png")
    if png.exists():
        print(f"  no PyMuPDF or pdftoppm: using {png.name}")
        return None
    raise SystemExit(f"cannot read {p}: install PyMuPDF or poppler, or keep the .png beside it")


def read(path, dpi=300):
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        im = read_pdf(p, dpi)
        if im is not None:
            return im
        p = p.with_suffix(".png")
    import matplotlib.image as mpimg

    im = mpimg.imread(p)
    return im[..., :3] if im.ndim == 3 else im


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("panels", nargs="+", help='"letter=path" items, "/" between rows')
    ap.add_argument("--width", type=float, default=7.2, help="figure width in inches")
    ap.add_argument("--gap", type=float, default=0.12, help="gap between panels and rows, inches")
    a = ap.parse_args()

    rows, row = [], []
    for item in a.panels:
        if item == "/":
            rows.append(row)
            row = []
        else:
            letter, path = item.split("=", 1)
            row.append((letter, read(path)))
    rows.append(row)
    rows = [r for r in rows if r]

    W, gap, lab = a.width, a.gap, 0.22  # label strip above each row
    heights = []
    for r in rows:
        aspect = sum(im.shape[1] / im.shape[0] for _, im in r)
        heights.append((W - gap * (len(r) - 1)) / aspect)
    H = sum(heights) + (lab + gap) * len(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"], "pdf.fonttype": 42}
    )
    fig = plt.figure(figsize=(W, H))
    y = H
    for r, h in zip(rows, heights):
        y -= lab
        x = 0.0
        for letter, im in r:
            w = h * im.shape[1] / im.shape[0]
            ax = fig.add_axes([x / W, (y - h) / H, w / W, h / H])
            ax.imshow(im, interpolation="lanczos")
            ax.axis("off")
            fig.text(x / W, (y + 0.04) / H, letter, fontsize=12, fontweight="bold", va="bottom", ha="left")
            x += w + gap
        y -= h + gap
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), dpi=300, facecolor="white")
    print(f"Saved -> {out.with_suffix('.png')} and .pdf ({W:.1f} x {H:.1f} in)")


if __name__ == "__main__":
    main()
