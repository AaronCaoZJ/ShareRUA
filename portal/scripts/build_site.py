"""Compile portal/registry/ + contributions/* into portal/site/data/catalog.{json,js}."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from portal.scripts.registry import load_registry, load_verified_registry
from datakit.scripts.validate import TURN_HIST_BUCKETS, compute_action_dim, hf_preview_download_url, hf_preview_filename


def _hf_fetch_headers() -> dict[str, str]:
    headers = {"User-Agent": "sharerua-site-builder/0.1"}
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _aggregate_dashboard(items: list[dict[str, Any]]) -> dict[str, Any]:
    pass_items = [d for d in items if d.get("validation_status") == "PASS"]
    by_data_origin: dict[str, int] = defaultdict(int)
    by_source_suite: dict[str, int] = defaultdict(int)
    by_benchmark: dict[str, int] = defaultdict(int)
    by_embodiment: dict[str, int] = defaultdict(int)
    by_cot_source: dict[str, int] = defaultdict(int)
    by_source_track: dict[str, int] = defaultdict(int)
    turn_histogram: dict[str, int] = {bucket: 0 for bucket in TURN_HIST_BUCKETS}
    contributors_seen: set[str] = set()
    by_date: dict[str, dict[str, int]] = defaultdict(lambda: {"episodes": 0, "datasets": 0})

    for d in pass_items:
        eps = int(d.get("episodes", 0))
        by_data_origin[str(d.get("data_origin") or "other")] += eps
        by_source_suite[str(d.get("source_suite") or "Custom")] += eps
        by_benchmark[str(d.get("benchmark_id") or "custom")] += eps
        by_embodiment[str(d.get("embodiment") or "unknown")] += eps
        by_cot_source[str(d.get("cot_source") or "none")] += eps
        by_source_track[str(d.get("source_track") or "offline_demo_converted")] += eps
        hist = d.get("turn_histogram") or {}
        for bucket in TURN_HIST_BUCKETS:
            turn_histogram[bucket] += int(hist.get(bucket, 0))
        for person in d.get("contributors", []):
            key = (person.get("github") or person.get("hf") or person.get("name", "")).strip()
            if key:
                contributors_seen.add(key)
        dt = str(d.get("submitted_at") or "unknown").strip() or "unknown"
        by_date[dt]["episodes"] += eps
        by_date[dt]["datasets"] += 1

    timeline: list[dict[str, Any]] = []
    cum_eps = 0
    cum_ds = 0
    for dt in sorted(by_date.keys()):
        cum_eps += by_date[dt]["episodes"]
        cum_ds += by_date[dt]["datasets"]
        timeline.append(
            {
                "date": dt,
                "episodes_cumulative": cum_eps,
                "datasets_cumulative": cum_ds,
            }
        )

    return {
        "totals": {
            "datasets": len(pass_items),
            "episodes": sum(int(d.get("episodes", 0)) for d in pass_items),
            "supervised_turns": sum(int(d.get("supervised_turns", 0)) for d in pass_items),
            "images": sum(int(d.get("images", 0)) for d in pass_items),
            "unique_tasks": sum(int(d.get("unique_tasks", 0)) for d in pass_items),
            "contributors": len(contributors_seen),
        },
        "by_data_origin": dict(sorted(by_data_origin.items(), key=lambda kv: kv[1], reverse=True)),
        "by_source_suite": dict(sorted(by_source_suite.items(), key=lambda kv: kv[1], reverse=True)),
        "by_benchmark": dict(sorted(by_benchmark.items(), key=lambda kv: kv[1], reverse=True)),
        "by_embodiment": dict(sorted(by_embodiment.items(), key=lambda kv: kv[1], reverse=True)),
        "by_cot_source": dict(sorted(by_cot_source.items(), key=lambda kv: kv[1], reverse=True)),
        "by_source_track": dict(sorted(by_source_track.items(), key=lambda kv: kv[1], reverse=True)),
        "turn_histogram": turn_histogram,
        "timeline": timeline,
    }


def build_site_catalog(repo_root: Path, fetch_reviews: bool = False) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    contributions_dir = repo_root / "contributions"
    site_dir = repo_root / "portal" / "site"
    data_dir = site_dir / "data"
    reviews_dir = site_dir / "reviews"
    contracts_dir = site_dir / "contracts"

    for d in (data_dir, reviews_dir, contracts_dir):
        d.mkdir(parents=True, exist_ok=True)

    wishlist = load_registry(repo_root)
    verified_reg = load_verified_registry(repo_root)
    verified_entries = verified_reg.get("entries", {})
    default_collection_url = verified_reg.get("collection_url", "https://huggingface.co/shareRUA")
    benchmarks_by_id = {b["id"]: dict(b) for b in wishlist.get("benchmarks", [])}
    for b in benchmarks_by_id.values():
        b["contributed_datasets"] = 0
        b["contributed_episodes"] = 0
        b["contributed_supervised_turns"] = 0

    datasets: list[dict[str, Any]] = []
    contributor_board: dict[str, dict[str, Any]] = {}

    if contributions_dir.exists():
        for sub_dir in sorted(contributions_dir.iterdir()):
            if not sub_dir.is_dir() or sub_dir.name.startswith("_") or sub_dir.name.startswith("."):
                continue
            sub_file = sub_dir / "submission.json"
            val_file = sub_dir / "validation_report.json"
            con_file = sub_dir / "contract.json"
            if not sub_file.exists():
                continue

            submission = json.loads(sub_file.read_text(encoding="utf-8"))
            report = json.loads(val_file.read_text(encoding="utf-8")) if val_file.exists() else {}
            contract = json.loads(con_file.read_text(encoding="utf-8")) if con_file.exists() else {}
            slug = submission.get("slug", sub_dir.name)
            stats = report.get("stats", {})
            is_example = bool(submission.get("is_example", False))
            ctype = submission.get("contribution_type", "new_dataset")
            hf_id = str(submission.get("hf_dataset_id", ""))
            preview_name = hf_preview_filename(hf_id)
            bid = str(submission.get("benchmark_id", "custom"))
            dmeta = submission.get("dataset_meta") if isinstance(submission.get("dataset_meta"), dict) else {}
            source_suite = benchmarks_by_id[bid]["source_suite"] if bid in benchmarks_by_id else "Custom"

            storage_format = str(
                report.get("storage_format") or ("parquet" if report.get("parquet_shards") else "jsonl_frames")
            )
            validation_scope = str(
                report.get("validation_scope") or ("sample_verified" if storage_format == "custom_adapter" else "full")
            )
            has_converter = (sub_dir / "converter.py").exists()
            converter_url = (
                f"https://github.com/rua-index/ShareRUA/blob/main/contributions/{slug}/converter.py"
                if has_converter
                else None
            )

            dest_rev = reviews_dir / f"{slug}.html"
            review_rel: str | None = None
            if is_example and submission.get("review_html_path"):
                example_rev = (repo_root / str(submission["review_html_path"])).resolve()
                if example_rev.exists():
                    shutil.copy2(example_rev, dest_rev)
                    review_rel = f"reviews/{slug}.html"
            elif fetch_reviews and preview_name and not is_example:
                resolve_url = f"https://huggingface.co/datasets/{hf_id}/resolve/main/{preview_name}"
                fetch_headers = _hf_fetch_headers()
                last_exc: Exception | None = None
                for _attempt in range(2):
                    try:
                        req = urllib.request.Request(resolve_url, headers=fetch_headers)
                        with urllib.request.urlopen(req, timeout=30) as resp:
                            dest_rev.write_bytes(resp.read())
                        review_rel = f"reviews/{slug}.html"
                        last_exc = None
                        break
                    except Exception as exc:
                        last_exc = exc
                if last_exc is not None:
                    if storage_format != "custom_adapter":
                        print(
                            f"WARNING: failed to fetch preview HTML for {slug} from {resolve_url}: {last_exc}",
                            file=sys.stderr,
                        )
                    review_rel = None
            elif not fetch_reviews and preview_name and not is_example:
                ws_rev = next(
                    (
                        p
                        for p in (
                            repo_root / "workspace" / slug / "hf_dataset" / preview_name,
                            repo_root / "workspace" / slug / "hf_parquet" / preview_name,
                            repo_root / "workspace" / slug / "staging" / preview_name,
                            repo_root / "workspace" / slug / preview_name,
                        )
                        if p.exists()
                    ),
                    None,
                )
                if ws_rev is not None:
                    shutil.copy2(ws_rev, dest_rev)
                    review_rel = f"reviews/{slug}.html"

            hf_review_url = (
                hf_preview_download_url(hf_id)
                if preview_name and not is_example and (storage_format != "custom_adapter" or review_rel is not None)
                else None
            )

            contract_rel = None
            if con_file.exists():
                dest_con = contracts_dir / f"{slug}.json"
                shutil.copy2(con_file, dest_con)
                contract_rel = f"contracts/{slug}.json"

            raw_hist = stats.get("turn_histogram") if isinstance(stats.get("turn_histogram"), dict) else {}
            turn_hist = {bucket: int(raw_hist.get(bucket, 0)) for bucket in TURN_HIST_BUCKETS}

            cert = verified_entries.get(slug) if isinstance(verified_entries.get(slug), dict) else {}
            in_collection = bool(cert.get("in_sharerua_collection", False)) and not is_example
            collection_url = str(cert.get("collection_url") or default_collection_url) if in_collection else ""
            superseded_by = str(cert.get("superseded_by") or "").strip() if not is_example else ""
            raw_notice = cert.get("quality_notice") if (not is_example and isinstance(cert.get("quality_notice"), dict)) else None
            quality_notice = (
                {
                    "summary": str(raw_notice.get("summary") or "").strip(),
                    "discussion_url": str(raw_notice.get("discussion_url") or "").strip(),
                }
                if raw_notice and str(raw_notice.get("summary") or "").strip()
                else None
            )

            entry = {
                "slug": slug,
                "title": submission.get("title", slug),
                "summary": submission.get("summary", ""),
                "benchmark_id": bid,
                "source_suite": source_suite,
                "contribution_type": ctype,
                "source_track": submission.get("source_track", "offline_demo_converted"),
                "cot_source": submission.get("cot_source", "none"),
                "dataset_meta": dmeta,
                "data_origin": str(dmeta.get("data_origin") or "other"),
                "rollout_method": str(dmeta.get("rollout_method") or dmeta.get("policy_or_agent") or ""),
                "cot_pattern": str(dmeta.get("cot_pattern") or ""),
                "outcome_tier": str(dmeta.get("outcome_tier") or ""),
                "dataset_split": str(
                    submission.get("dataset_split")
                    or ("example" if is_example else ("train" if bool(submission.get("training_eligible", True)) else "eval"))
                ),
                "training_eligible": bool(submission.get("training_eligible", True)),
                "is_example": is_example,
                "hf_dataset_id": hf_id,
                "hf_review_url": hf_review_url,
                "maintainer_verified": bool(cert) and not is_example,
                "verified_at": str(cert.get("verified_at") or ""),
                "verified_by": str(cert.get("verified_by") or ""),
                "in_sharerua_collection": in_collection,
                "sharerua_collection_url": collection_url,
                "source_dataset_url": submission.get("source_dataset_url", ""),
                "supersedes": submission.get("supersedes") if ctype == "replacement_dataset" else None,
                "superseded_by": superseded_by,
                "quality_notice": quality_notice,
                "license": submission.get("license", "MIT"),
                "holdout_verified": bool(submission.get("holdout_verified", False)),
                "holdout_statement": submission.get("holdout_statement", ""),
                "submitted_at": submission.get("submitted_at", ""),
                "contributors": submission.get("contributors", []),
                "embodiment": contract.get("embodiment", "unknown"),
                "cameras": [c.get("id") for c in contract.get("cameras", []) if isinstance(c, dict)],
                "control_mode": contract.get("action_spec", {}).get("control_mode", ""),
                "action_dim": compute_action_dim(contract),
                "action_frame": contract.get("action_spec", {}).get("coordinate_frame", ""),
                "validation_status": report.get("status", "UNVALIDATED"),
                "storage_format": storage_format,
                "validation_scope": validation_scope,
                "has_converter": has_converter,
                "converter_url": converter_url,
                "episodes": int(stats.get("episodes", 0)),
                "supervised_turns": int(stats.get("supervised_turns", 0)),
                "images": int(stats.get("image_references", 0)),
                "unique_tasks": int(stats.get("unique_tasks", 0)),
                "unique_layouts": int(stats.get("unique_layouts", 0)),
                "max_episodes_per_layout": int(stats.get("max_episodes_per_layout", 0)),
                "layouts_over_cap": int(stats.get("layouts_over_cap", 0)),
                "success_episodes": int(stats.get("success_episodes", 0)),
                "outcome_tier_counts": stats.get("outcome_tier_counts", {}),
                "turn_histogram": turn_hist,
                "avg_rationale_words": float(stats.get("avg_rationale_words", 0.0)),
                "review_url": review_rel,
                "contract_url": contract_rel,
            }
            datasets.append(entry)

    # A superseded version stays on the record, but its episodes must not be
    # counted twice once a replacement has been merged.
    superseded_slugs = {
        d["slug"] for d in datasets if not d["is_example"] and str(d.get("superseded_by", "")).strip()
    }
    for d in datasets:
        d["is_superseded"] = d["slug"] in superseded_slugs
        if d["is_superseded"]:
            d["in_sharerua_collection"] = False
            d["sharerua_collection_url"] = ""

    for entry in datasets:
        is_example = entry["is_example"]
        bid = entry["benchmark_id"]
        ctype = entry["contribution_type"]
        if not is_example and entry["validation_status"] == "PASS":
            if bid in benchmarks_by_id and not entry["is_superseded"]:
                b = benchmarks_by_id[bid]
                b["contributed_datasets"] += 1
                b["contributed_episodes"] += entry["episodes"]
                b["contributed_supervised_turns"] += entry["supervised_turns"]
                if b["status"] == "wanted":
                    b["status"] = "collecting"

            for person in entry["contributors"]:
                key = (person.get("github") or person.get("hf") or person.get("name", "")).strip()
                if not key:
                    continue
                rec = contributor_board.setdefault(
                    key,
                    {
                        "name": person.get("name", key),
                        "github": person.get("github", ""),
                        "hf": person.get("hf", ""),
                        "affiliation": person.get("affiliation", ""),
                        "datasets": 0,
                        "episodes": 0,
                        "supervised_turns": 0,
                        "contribution_types": [],
                    },
                )
                rec["datasets"] += 1
                rec["episodes"] += entry["episodes"]
                rec["supervised_turns"] += entry["supervised_turns"]
                if ctype not in rec["contribution_types"]:
                    rec["contribution_types"].append(ctype)

    community_datasets = [d for d in datasets if not d["is_example"]]
    covered_benchmarks = sum(1 for b in benchmarks_by_id.values() if b["contributed_datasets"] > 0)
    collected_count = sum(1 for d in community_datasets if d["in_sharerua_collection"])

    coverage = [
        {
            "id": b["id"],
            "name": b["name"],
            "source_suite": b["source_suite"],
            "target_episodes": int(b.get("target_episodes", 0)),
            "contributed_episodes": int(b.get("contributed_episodes", 0)),
        }
        for b in benchmarks_by_id.values()
        if int(b.get("target_episodes", 0)) > 0
    ]

    catalog = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wave1_policy": wishlist.get("wave1_policy", {"wave_name": "Wave 1", "contributor_cap": 50, "max_episodes_per_layout": 10}),
        "ecosystem_links": wishlist.get("ecosystem_links", {}),
        "summary": {
            "total_benchmarks_tracked": len(benchmarks_by_id),
            "benchmarks_with_community_data": covered_benchmarks,
            "community_datasets": len(community_datasets),
            "collected_in_hf_sharerua": collected_count,
            "example_datasets": len(datasets) - len(community_datasets),
            "community_episodes": sum(d["episodes"] for d in community_datasets),
            "community_supervised_turns": sum(d["supervised_turns"] for d in community_datasets),
            "contributors_count": len(contributor_board),
        },
        "dashboard": {
            "community": _aggregate_dashboard(community_datasets),
            "all": _aggregate_dashboard(datasets),
            "coverage": coverage,
        },
        "benchmarks": list(benchmarks_by_id.values()),
        "datasets": datasets,
        "contributors": sorted(
            contributor_board.values(),
            key=lambda c: (c["episodes"], c["datasets"]),
            reverse=True,
        ),
        "reference_public_sources": wishlist.get("reference_public_sources", []),
    }

    json_text = json.dumps(catalog, indent=2, ensure_ascii=False) + "\n"
    (data_dir / "catalog.json").write_text(json_text, encoding="utf-8")
    (data_dir / "catalog.js").write_text(
        "window.SHARERUA_CATALOG = " + json.dumps(catalog, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    return catalog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_site.py",
        description="Rebuild portal/site/data/catalog.{json,js} from portal/registry and contributions.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Path to the shareRUA git repository root",
    )
    parser.add_argument(
        "--fetch-reviews",
        action="store_true",
        help="Fetch previews from each contributor's public Hugging Face repo into portal/site/reviews/ (for GitHub Pages build)",
    )
    args = parser.parse_args(argv)
    catalog = build_site_catalog(args.repo_root, fetch_reviews=args.fetch_reviews)
    print(
        f"Built site catalog: {catalog['summary']['total_benchmarks_tracked']} benchmarks tracked, "
        f"{catalog['summary']['community_datasets']} community datasets, "
        f"{catalog['summary']['example_datasets']} reference examples."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
