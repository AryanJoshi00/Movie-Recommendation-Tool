"""Fetch a MovieLens dataset from grouplens.org into ./data.

Usage:
    python scripts/download_data.py                # ml-latest-small (app, ~1 MB)
    python scripts/download_data.py --dataset ml-1m
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from movierec.data import DATASETS, download  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="ml-latest-small", choices=sorted(DATASETS))
    args = parser.parse_args()
    folder = download(args.dataset)
    print(f"{args.dataset} is ready in {folder}")


if __name__ == "__main__":
    main()
