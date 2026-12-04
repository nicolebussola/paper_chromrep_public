"""Record the environment and invocation of one pipeline task."""

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def main():
    output, step, task, *arguments = sys.argv[1:]
    repo = Path(__file__).resolve().parent.parent
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True)
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": revision.stdout.strip() or None,
        "python": sys.executable,
        "python_version": platform.python_version(),
        "step": step,
        "task": task,
        "arguments": arguments,
        "configuration": {key: value for key, value in os.environ.items() if key.startswith("CR_")},
        "packages": {
            dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions() if dist.metadata["Name"]
        },
    }
    folder = Path(output) / "provenance"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", prefix=Path(step).stem + "_", suffix=".json", dir=folder, delete=False
    ) as target:
        json.dump(metadata, target, indent=2, sort_keys=True)
        target.write("\n")


if __name__ == "__main__":
    main()
