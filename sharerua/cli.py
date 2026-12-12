"""Command-line entrypoint for ShareRUA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sharerua.audit_pr import audit_contribution, format_audit_markdown
from sharerua.packer import pack_submission, pr_attachments_dir
from sharerua.review_builder import DEFAULT_MAX_REVIEW_TURNS, build_review_html
from sharerua.site_builder import build_site_catalog
from sharerua.validate import hf_preview_filename, resolve_dataset_dir, validate_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sharerua",
        description="Validate RUA trajectory data, build offline trajectory previews, audit PRs, and build the ShareRUA Hub.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a dataset directory against ShareRUA RUA trajectory rules")
    p_val.add_argument("dataset_dir", type=Path, help="Directory containing rollouts.jsonl and contract.json")
    p_val.add_argument("--no-write", action="store_true", help="Print report without writing validation_report.json")
    p_val.add_argument(
        "--max-per-layout",
        type=int,
        default=10,
        help="Recommended max trajectories per layout for a single method x CoT lane (default: 10)",
    )
    p_val.add_argument(
        "--strict-layout-cap",
        action="store_true",
        help="Fail validation if any single layout exceeds --max-per-layout instead of warning",
    )

    p_rev = sub.add_parser("build-review", help="Build a standalone trajectory preview for visual inspection")
    p_rev.add_argument("dataset_dir", type=Path, help="Dataset directory containing rollouts.jsonl and contract.json")
    p_rev.add_argument("--output", type=Path, default=None, help="Output HTML path (defaults to <dataset-name>.html inside the dataset directory)")
    p_rev.add_argument("--max-episodes", type=int, default=5, help="Maximum sampled episodes to embed (default: 5)")
    p_rev.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_REVIEW_TURNS,
        help=f"Maximum evenly sampled turns per episode in the preview (default: {DEFAULT_MAX_REVIEW_TURNS}; 0 = all turns)",
    )
    p_rev.add_argument("--seed", type=int, default=None, help="Optional random seed for episode sampling (default: random)")

    p_pack = sub.add_parser(
        "pack-submission",
        help="Validate, generate the HF README and dataset-named preview and ZIP, and stage conflict-free JSON PR artifacts in contributions/<slug>/",
    )
    p_pack.add_argument("dataset_dir", type=Path, help="Validated dataset directory with submission.json")
    p_pack.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the shareRUA git repository root",
    )
    p_pack.add_argument("--max-episodes", type=int, default=5, help="Episodes to embed in the preview")
    p_pack.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_REVIEW_TURNS,
        help=f"Maximum evenly sampled turns per episode in the preview (default: {DEFAULT_MAX_REVIEW_TURNS}; 0 = all turns)",
    )
    p_pack.add_argument("--seed", type=int, default=None, help="Optional random seed for preview episode sampling (default: random)")
    p_pack.add_argument(
        "--preview-site",
        action="store_true",
        help="(Default enabled) Rebuild git-ignored site/ preview files so you can preview your card locally",
    )
    p_pack.add_argument(
        "--no-preview-site",
        action="store_true",
        help="Skip rebuilding the local git-ignored site/ preview",
    )

    p_aud = sub.add_parser(
        "audit-pr",
        help="Maintainer & CI audit of a contributions/<slug>/ PR directory (and optional remote HF repo check)",
    )
    p_aud.add_argument("target", type=str, help="Path to contributions/<slug> or slug name")
    p_aud.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the shareRUA git repository root",
    )
    p_aud.add_argument("--verify-hf", action="store_true", help="Verify contributor HF dataset is public and matches LFS SHA256")
    p_aud.add_argument(
        "--review-html",
        type=Path,
        default=None,
        help="Optional local path to an unzipped preview HTML downloaded from the PR conversation",
    )
    p_aud.add_argument("--markdown", action="store_true", help="Output GitHub PR review summary in Markdown")

    p_site = sub.add_parser("build-site", help="Rebuild site/data/catalog.{json,js} from registry and contributions")
    p_site.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the shareRUA git repository root",
    )
    p_site.add_argument(
        "--fetch-reviews",
        action="store_true",
        help="Fetch previews from each contributor's public Hugging Face repo into site/reviews/ (for GitHub Pages build)",
    )

    args = parser.parse_args(argv)

    if args.command == "validate":
        report = validate_dataset(
            args.dataset_dir,
            write_report=not args.no_write,
            max_per_layout=args.max_per_layout,
            strict_layout_cap=args.strict_layout_cap,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["status"] == "PASS" else 1

    if args.command == "build-review":
        out = build_review_html(
            args.dataset_dir,
            output_path=args.output,
            max_episodes=args.max_episodes,
            max_turns=args.max_turns,
            seed=args.seed,
        )
        print(f"Built offline trajectory preview: {out}")
        return 0

    if args.command == "pack-submission":
        try:
            contrib_dir = pack_submission(
                args.dataset_dir,
                repo_root=args.repo_root,
                max_review_episodes=args.max_episodes,
                max_review_turns=args.max_turns,
                review_seed=args.seed,
                rebuild_site=not args.no_preview_site,
            )
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        hf_dir = resolve_dataset_dir(args.dataset_dir)
        hf_id = json.loads((hf_dir / "submission.json").read_text(encoding="utf-8")).get(
            "hf_dataset_id", "<your-hf-org>/<dataset-name>"
        )
        review_html_file = hf_dir / hf_preview_filename(hf_id)
        preflight = audit_contribution(
            contrib_dir,
            repo_root=args.repo_root,
            verify_hf=False,
            review_html_path=review_html_file,
        )
        pr_dir = pr_attachments_dir(hf_dir, contrib_dir.name)
        print(f"Staged lightweight PR submission files in: {contrib_dir}")
        print(f"HF upload folder (pure dataset files):     {hf_dir}")
        print(f"PR attachments folder (description + zip): {pr_dir}")
        print(f"Local preflight audit: {preflight['status']} (errors={len(preflight['errors'])}, warnings={len(preflight['warnings'])})")
        w1 = preflight.get("coexistence_and_quota") or {}
        if w1.get("status"):
            print(f"Wave-1 coexistence status: {w1['status']}")
        review_zip_file = pr_dir / review_html_file.with_suffix(".zip").name
        if review_html_file.exists() and review_zip_file.exists():
            html_mib = review_html_file.stat().st_size / (1024 * 1024)
            zip_mib = review_zip_file.stat().st_size / (1024 * 1024)
            print(f"Review viewer size: {review_html_file.name}={html_mib:.2f} MiB, {review_zip_file.name}={zip_mib:.2f} MiB")
            if zip_mib > 10.0:
                print(
                    f"WARNING: {review_zip_file.name} is {zip_mib:.2f} MiB (> 10 MiB GitHub PR attachment comfort limit). "
                    "Install Pillow or re-run with --max-episodes 3 so PR drag-and-drop succeeds."
                )
        print("\nNext steps:")
        print(f"  1. Visually inspect trajectory viewer: {review_html_file}")
        if not args.no_preview_site:
            print(
                "     Optional local portal preview (git-ignored, never enters PR):\n"
                "       python3 -m http.server 8765 -d site   # open http://127.0.0.1:8765/"
            )
        print(
            f"  2. Open-source full dataset folder under YOUR Hugging Face namespace ({hf_id}):\n"
            f"       hf auth login   # once\n"
            f"       hf repo create {hf_id} --repo-type dataset --exist-ok\n"
            f"       hf upload {hf_id} {hf_dir} --repo-type dataset\n"
            "     (For older huggingface_hub installs, replace `hf` with `huggingface-cli`.)"
        )
        print(
            f"  3. Open a PR committing ONLY contributions/{contrib_dir.name}/ (NO .html / .zip / site/data/),\n"
            f"     paste {pr_dir / 'PR_DESCRIPTION.md'}, and drag & drop\n"
            f"     {review_zip_file} into the PR description or comment."
        )
        return 0

    if args.command == "audit-pr":
        target_path = Path(args.target)
        if not target_path.exists():
            target_path = args.repo_root.resolve() / "contributions" / args.target
        if not target_path.exists():
            print(f"ERROR: Contribution directory not found: {target_path}", file=sys.stderr)
            return 1
        audit = audit_contribution(
            target_path,
            repo_root=args.repo_root,
            verify_hf=args.verify_hf,
            review_html_path=args.review_html,
        )
        if args.markdown:
            print(format_audit_markdown(audit), end="")
        else:
            print(json.dumps(audit, indent=2, ensure_ascii=False))
        return 0 if audit["status"] == "PASS" else 1

    if args.command == "build-site":
        catalog = build_site_catalog(args.repo_root, fetch_reviews=args.fetch_reviews)
        print(
            f"Built site catalog: {catalog['summary']['total_benchmarks_tracked']} benchmarks tracked, "
            f"{catalog['summary']['community_datasets']} community datasets, "
            f"{catalog['summary']['example_datasets']} reference examples."
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
