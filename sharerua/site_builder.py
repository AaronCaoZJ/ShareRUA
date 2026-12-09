"""Compile registry/wishlist.json + contributions/* into docs/data/catalog.{json,js}."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any
import urllib.request


def build_site_catalog(repo_root: Path, fetch_reviews: bool = False) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    wishlist_path = repo_root / "registry" / "wishlist.json"
    contributions_dir = repo_root / "contributions"
    docs_dir = repo_root / "docs"
    data_dir = docs_dir / "data"
    reviews_dir = docs_dir / "reviews"
    contracts_dir = docs_dir / "contracts"

    for d in (data_dir, reviews_dir, contracts_dir):
        d.mkdir(parents=True, exist_ok=True)

    wishlist = json.loads(wishlist_path.read_text(encoding="utf-8"))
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

            dest_rev = reviews_dir / f"{slug}.html"
            review_rel: str | None = None
            local_rev = sub_dir / "review.html"

            if local_rev.exists():
                shutil.copy2(local_rev, dest_rev)
                review_rel = f"reviews/{slug}.html"
            elif is_example and submission.get("review_html_path"):
                example_rev = (repo_root / str(submission["review_html_path"])).resolve()
                if example_rev.exists():
                    shutil.copy2(example_rev, dest_rev)
                    review_rel = f"reviews/{slug}.html"
            elif fetch_reviews and hf_id and not is_example:
                resolve_url = f"https://huggingface.co/datasets/{hf_id}/resolve/main/review.html"
                try:
                    req = urllib.request.Request(resolve_url, headers={"User-Agent": "sharerua-site-builder/0.1"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        dest_rev.write_bytes(resp.read())
                    review_rel = f"reviews/{slug}.html"
                except Exception:
                    review_rel = None

            hf_review_url = (
                f"https://huggingface.co/datasets/{hf_id}/blob/main/review.html"
                if hf_id and not is_example
                else None
            )

            contract_rel = None
            if con_file.exists():
                dest_con = contracts_dir / f"{slug}.json"
                shutil.copy2(con_file, dest_con)
                contract_rel = f"contracts/{slug}.json"

            entry = {
                "slug": slug,
                "title": submission.get("title", slug),
                "summary": submission.get("summary", ""),
                "benchmark_id": submission.get("benchmark_id", "custom"),
                "contribution_type": ctype,
                "source_track": submission.get("source_track", "offline_demo_converted"),
                "cot_source": submission.get("cot_source", "none"),
                "training_eligible": bool(submission.get("training_eligible", True)),
                "is_example": is_example,
                "hf_dataset_id": hf_id,
                "hf_review_url": hf_review_url,
                "in_sharerua_collection": bool(submission.get("in_sharerua_collection", False)),
                "sharerua_collection_url": submission.get(
                    "sharerua_collection_url", "https://huggingface.co/shareRUA"
                ),
                "source_dataset_url": submission.get("source_dataset_url", ""),
                "license": submission.get("license", "MIT"),
                "holdout_verified": bool(submission.get("holdout_verified", False)),
                "holdout_statement": submission.get("holdout_statement", ""),
                "submitted_at": submission.get("submitted_at", ""),
                "contributors": submission.get("contributors", []),
                "embodiment": contract.get("embodiment", "unknown"),
                "cameras": [c.get("id") for c in contract.get("cameras", []) if isinstance(c, dict)],
                "control_mode": contract.get("action_spec", {}).get("control_mode", ""),
                "validation_status": report.get("status", "UNVALIDATED"),
                "episodes": int(stats.get("episodes", 0)),
                "supervised_turns": int(stats.get("supervised_turns", 0)),
                "avg_rationale_words": float(stats.get("avg_rationale_words", 0.0)),
                "review_url": review_rel,
                "contract_url": contract_rel,
            }
            datasets.append(entry)

            if not is_example and entry["validation_status"] == "PASS":
                bid = entry["benchmark_id"]
                if bid in benchmarks_by_id:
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

    catalog = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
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
