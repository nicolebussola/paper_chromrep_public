"""Patch the Caduceus checkpoint and mamba_ssm so Caduceus loads with current transformers."""

import argparse
import importlib.util
import os
import re
import shutil
import sys
from pathlib import Path

TIE_OLD = re.compile(r"def tie_weights\(self\):")
TIE_NEW = "def tie_weights(self, *args, **kwargs):"

GEN_OLD = "from transformers.generation import GreedySearchDecoderOnlyOutput, SampleDecoderOnlyOutput, TextStreamer\n"
GEN_NEW = """\
# transformers >= 4.5x removed the GreedySearch*/Sample* output classes.  Caduceus
# only needs the encoder forward pass, never mamba_ssm's generation helpers, so
# stub them rather than pin transformers back and break the rest of the env.
try:
    from transformers.generation import (GreedySearchDecoderOnlyOutput,
                                         SampleDecoderOnlyOutput, TextStreamer)
except ImportError:  # pragma: no cover
    from transformers.generation import TextStreamer

    class GreedySearchDecoderOnlyOutput:  # unused placeholder
        pass

    class SampleDecoderOnlyOutput:        # unused placeholder
        pass
"""


def write(path: Path, new: str, dry: bool) -> None:
    if dry:
        print(f"  would patch {path}")
        return
    backup = path.with_name(path.name + ".orig")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(new)
    print(f"  patched {path}  (original: {backup.name})")


def patch_tie_weights(path: Path, dry: bool) -> None:
    src = path.read_text()
    new, n = TIE_OLD.subn(TIE_NEW, src)
    if n == 0:
        state = "already patched" if TIE_NEW in src else "no tie_weights(self) found, left alone"
        print(f"  {path}: {state}")
        return
    print(f"  {path}: {n} tie_weights definition(s)")
    write(path, new, dry)


def patch_generation(path: Path, dry: bool) -> None:
    src = path.read_text()
    if "except ImportError" in src and "GreedySearchDecoderOnlyOutput" in src:
        print(f"  {path}: already patched")
        return
    if GEN_OLD not in src:
        sys.exit(f"{path}: the expected import line is not there; this mamba_ssm version needs checking by hand")
    write(path, src.replace(GEN_OLD, GEN_NEW), dry)


def hf_module_copies() -> list[Path]:
    """Copies of modeling_caduceus.py that transformers has cached from earlier loads."""
    root = Path(
        os.environ.get(
            "HF_MODULES_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "modules"
        )
    )
    return sorted(root.glob("transformers_modules/**/modeling_caduceus.py")) if root.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint", type=Path, help="Caduceus-PS checkpoint directory (holds modeling_caduceus.py)")
    ap.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    a = ap.parse_args()

    model = a.checkpoint / "modeling_caduceus.py"
    if not model.exists():
        sys.exit(f"{model} not found: is {a.checkpoint} the Caduceus checkpoint directory?")
    print("tie_weights:")
    for p in [model] + hf_module_copies():
        patch_tie_weights(p, a.dry_run)

    print("mamba_ssm generation imports:")
    spec = importlib.util.find_spec("mamba_ssm")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("  mamba_ssm is not installed (README, Requirements, gives the wheel)")
    patch_generation(Path(spec.submodule_search_locations[0]) / "utils" / "generation.py", a.dry_run)


if __name__ == "__main__":
    main()
