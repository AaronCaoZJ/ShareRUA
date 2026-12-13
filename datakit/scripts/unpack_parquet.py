"""Unpack a Hugging Face ShareRUA Parquet dataset (data/*.parquet) back into rollouts.jsonl + frames/."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datakit.scripts.parquet_io import unpack_parquet_to_staging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="unpack_parquet.py",
        description="Unpack a ShareRUA Parquet dataset directory (data/*.parquet) into rollouts.jsonl + frames/.",
    )
    parser.add_argument("parquet_dir", type=Path, help="Directory containing data/*.parquet")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination directory for unpacked rollouts.jsonl, frames/, contract.json, and submission.json",
    )
    args = parser.parse_args(argv)
    stats = unpack_parquet_to_staging(args.parquet_dir, args.out)
    print(
        f"Unpacked {stats['shards']} Parquet shard(s): "
        f"{stats['episodes']} episodes, {stats['images']} images -> {args.out.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
