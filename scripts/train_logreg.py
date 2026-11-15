"""Train the active src/ model (currently v2 structure logreg) into submission/.

Prefer ``scripts/train_version.py --version v1|v2|v3`` for versioned runs.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    args, unknown = parser.parse_known_args()

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_version.py"),
        "--version",
        "v2",
        "--epochs",
        str(args.epochs),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        *unknown,
    ]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
