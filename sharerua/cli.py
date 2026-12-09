"""Command-line entrypoint for ShareRUA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sharerua.packer import pack_submission
from sharerua.review_builder import build_review_html
from sharerua.site_builder import build_site_catalog
from sharerua.validate import validate_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sharerua",
        description="Validate StarRUA trajectories, build offline review.html, and register ShareRUA contributions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a dataset directory against StarRUA & ShareRUA rules")
    p_val.add_argument("dataset_dir", type=Path, help="Directory containing rollouts.jsonl and contract.json")
    p_val.add_argument("--no-write", action="store_true", help="Print report without writing validation_report.json")

    p_rev = sub.add_parser("build-review", help="Build standalone offline review.html for visual inspection")
    p_rev.add_argument("dataset_dir", type=Path, help="Dataset directory containing rollouts.jsonl and contract.json")
    p_rev.add_argument("--output", type=Path, default=None, help="Output HTML path (defaults to <dataset_dir>/review.html)")
    p_rev.add_argument("--max-episodes", type=int, default=5, help="Maximum sampled episodes to embed (default: 5)")

    p_pack = sub.add_parser(
        "pack-submission",
        help="Validate, generate HF README.md + review.html, and stage lightweight PR artifacts in contributions/<slug>/",
    )
    p_pack.add_argument("dataset_dir", type=Path, help="Validated dataset directory with submission.json")
    p_pack.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the shareRUA git repository root",
    )
    p_pack.add_argument("--max-episodes", type=int, default=5, help="Episodes to embed in review.html")

    p_site = sub.add_parser("build-site", help="Rebuild docs/data/catalog.{json,js} from registry and contributions")
    p_site.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the shareRUA git repository root",
    )

    args = parser.parse_args(argv)

    if args.command == "validate":
        report = validate_dataset(args.dataset_dir, write_report=not args.no_write)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["status"] == "PASS" else 1

    if args.command == "build-review":
        out = build_review_html(args.dataset_dir, output_path=args.output, max_episodes=args.max_episodes)
        print(f"Built offline review page: {out}")
        return 0

    if args.command == "pack-submission":
        try:
            contrib_dir = pack_submission(
                args.dataset_dir,
                repo_root=args.repo_root,
                max_review_episodes=args.max_episodes,
            )
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        hf_id = json.loads((args.dataset_dir / "submission.json").read_text(encoding="utf-8")).get(
            "hf_dataset_id", "<your-hf-org>/<dataset-name>"
        )
        print(f"Staged PR submission files in: {contrib_dir}")
        print("\nNext steps:")
        print(f"  1. Open {args.dataset_dir.resolve() / 'review.html'} in a browser to visually verify frames & actions.")
        print(f"  2. Upload full dataset to Hugging Face:\n       hf upload {hf_id} {args.dataset_dir.resolve()} --repo-type dataset")
        print(f"  3. Commit contributions/{contrib_dir.name}/ and open a Pull Request to github.com/shareRUA/shareRUA!")
        return 0

    if args.command == "build-site":
        catalog = build_site_catalog(args.repo_root)
        print(
            f"Built site catalog: {catalog['summary']['total_benchmarks_tracked']} benchmarks tracked, "
            f"{catalog['summary']['community_datasets']} community datasets, "
            f"{catalog['summary']['example_datasets']} reference examples."
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

