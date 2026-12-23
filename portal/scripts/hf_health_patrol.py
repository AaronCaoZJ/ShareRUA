#!/usr/bin/env python3
"""ShareRUA Maintainer HF Health Patrol & Lightweight Receipt Sync Tool.

Patrol mode (default):
  Check all merged contributions/<slug>/ against live Hugging Face repos without blocking Pages deploys.
  Classifies each dataset into:
    - SYNCED           : Verified at pinned hf_revision (or main) with no newer upstream commits
    - UPSTREAM_UPDATED : Pinned hf_revision verified PASS, and HF main has newer commits available
    - DRIFTED          : HF repo reachable, but live files/SHA256 drifted from validation_report.json
    - UNREACHABLE      : HF repo unreachable, private (when disallowed), or missing required preview HTML
    - LOCAL_ERROR      : Local schema/submission/contract validation error

Sync mode (--sync <slug>):
  Pin submission.json -> hf_revision to the resolved 40-char HF commit SHA and refresh
  validation_report.json Parquet shard (or rollouts.jsonl) LFS SHA256s + sizes from HF Hub.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from portal.scripts.audit_pr import (
    _allow_private_hf_env,
    _fetch_hf_tree,
    _hf_headers,
    _resolve_hf_token,
    audit_contribution,
)


def classify_patrol_entry(audit: dict[str, Any]) -> str:
    """Classify a single contribution audit result into a patrol health state."""
    hf = audit.get("hf_remote_verification") or {}
    errors = list(audit.get("errors") or [])

    if not errors:
        if hf.get("upstream_updated"):
            return "UPSTREAM_UPDATED"
        return "SYNCED"

    if hf.get("checked") and not hf.get("reachable"):
        return "UNREACHABLE"

    # Separate drift-only remote mismatches from unreachable / local errors
    drift_markers = (
        "LFS SHA256 (",
        "is missing declared Parquet shard",
        "does not match validation_report.json",
    )
    hf_hard_markers = (
        "is marked private",
        "HTTP ",
        "must contain root",
        "is missing or cannot serve root",
        "appears empty",
        "is missing 'data/' directory",
        "does not contain root 'rollouts.jsonl'",
    )
    has_drift = any(any(m in e for m in drift_markers) for e in errors)
    has_hf_hard = any(any(m in e for m in hf_hard_markers) for e in errors)
    has_other = any(
        not any(m in e for m in drift_markers) and not any(m in e for m in hf_hard_markers)
        for e in errors
    )

    if has_other:
        return "LOCAL_ERROR"
    if has_hf_hard:
        return "UNREACHABLE"
    if has_drift:
        return "DRIFTED"
    return "LOCAL_ERROR"


def fetch_latest_hf_commit(hf_dataset_id: str, hf_token: str | None = None) -> dict[str, str]:
    """Fetch latest commit SHA, date, and title on HF main branch (best effort)."""
    headers = _hf_headers(_resolve_hf_token(hf_token))
    info = {"sha": "", "date": "", "title": ""}
    try:
        req = urllib.request.Request(
            f"https://huggingface.co/api/datasets/{hf_dataset_id}/commits/main",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            commits = json.loads(resp.read().decode("utf-8"))
        if isinstance(commits, list) and commits:
            top = commits[0]
            info["sha"] = str(top.get("id") or "")
            info["date"] = str(top.get("date") or "")
            info["title"] = str(top.get("title") or "").strip()
    except Exception:
        pass
    return info


def run_patrol(
    repo_root: Path,
    slug: str | None = None,
    hf_token: str | None = None,
    allow_private_hf: bool | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    contrib_root = repo_root / "contributions"
    resolved_token = _resolve_hf_token(hf_token)
    resolved_allow_private = _allow_private_hf_env() if allow_private_hf is None else bool(allow_private_hf)

    targets: list[Path] = []
    if slug:
        p = contrib_root / slug
        if not p.is_dir():
            raise FileNotFoundError(f"Contribution directory not found: {p}")
        targets = [p]
    else:
        for p in sorted(contrib_root.iterdir()):
            if not p.is_dir() or p.name.startswith("_"):
                continue
            sub_file = p / "submission.json"
            if sub_file.exists():
                try:
                    sub = json.loads(sub_file.read_text(encoding="utf-8"))
                    if sub.get("is_example"):
                        continue
                except Exception:
                    pass
            targets.append(p)

    results: list[dict[str, Any]] = []
    counts = {"SYNCED": 0, "UPSTREAM_UPDATED": 0, "DRIFTED": 0, "UNREACHABLE": 0, "LOCAL_ERROR": 0}

    for cdir in targets:
        audit = audit_contribution(
            cdir,
            repo_root=repo_root,
            verify_hf=True,
            hf_token=resolved_token,
            allow_private_hf=resolved_allow_private,
        )
        state = classify_patrol_entry(audit)
        counts[state] = counts.get(state, 0) + 1
        hf = audit.get("hf_remote_verification") or {}
        hf_id = str(audit.get("hf_dataset_id") or "")
        latest_commit = (
            fetch_latest_hf_commit(hf_id, resolved_token)
            if state in {"UPSTREAM_UPDATED", "DRIFTED"} and hf_id
            else {"sha": str(hf.get("remote_main_sha") or ""), "date": "", "title": ""}
        )
        results.append(
            {
                "slug": cdir.name,
                "state": state,
                "hf_dataset_id": hf_id,
                "hf_revision": audit.get("hf_revision") or "main",
                "pinned_revision": bool(hf.get("pinned_revision")),
                "remote_main_sha": hf.get("remote_main_sha") or latest_commit.get("sha") or "",
                "latest_commit_title": latest_commit.get("title") or "",
                "latest_commit_date": latest_commit.get("date") or "",
                "storage_format": audit.get("storage_format") or "",
                "is_public": hf.get("is_public"),
                "episodes": audit.get("reported_episodes", 0),
                "errors": audit.get("errors") or [],
                "warnings": audit.get("warnings") or [],
            }
        )

    return {
        "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total": len(results),
        "counts": counts,
        "entries": results,
    }


def format_patrol_markdown(report: dict[str, Any]) -> str:
    c = report["counts"]
    lines = [
        "### ShareRUA Hugging Face Health Patrol",
        "",
        f"- **Checked at**: `{report['checked_at']}` · **Datasets**: `{report['total']}`",
        (
            f"- **Summary**: "
            f"✅ SYNCED `{c.get('SYNCED', 0)}` · "
            f"🔄 UPSTREAM_UPDATED `{c.get('UPSTREAM_UPDATED', 0)}` · "
            f"🟠 DRIFTED `{c.get('DRIFTED', 0)}` · "
            f"❌ UNREACHABLE `{c.get('UNREACHABLE', 0)}` · "
            f"🔴 LOCAL_ERROR `{c.get('LOCAL_ERROR', 0)}`"
        ),
        "",
        "| Slug | State | HF Repo | Pinned Rev | HF `main` | Notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    badge = {
        "SYNCED": "✅ SYNCED",
        "UPSTREAM_UPDATED": "🔄 UPSTREAM_UPDATED",
        "DRIFTED": "🟠 DRIFTED",
        "UNREACHABLE": "❌ UNREACHABLE",
        "LOCAL_ERROR": "🔴 LOCAL_ERROR",
    }
    for e in report["entries"]:
        rev = str(e.get("hf_revision") or "main")
        rev_short = rev[:10] if len(rev) == 40 else rev
        main_sha = str(e.get("remote_main_sha") or "")[:10] or "-"
        note = ""
        if e["state"] in {"UPSTREAM_UPDATED", "DRIFTED"}:
            title = e.get("latest_commit_title") or ""
            err_n = len(e.get("errors") or [])
            parts = []
            if err_n:
                parts.append(f"{err_n} shard/file diff(s)")
            if title:
                parts.append(f"latest: `{title[:60]}`")
            note = "; ".join(parts) or "Upstream commit differs"
        elif e["errors"]:
            note = str(e["errors"][0])[:90]
        elif e.get("is_public") is False:
            note = "Private staging repo"
        else:
            note = "OK"
        hf_id = e.get("hf_dataset_id") or "-"
        lines.append(
            f"| `{e['slug']}` | {badge.get(e['state'], e['state'])} | "
            f"[`{hf_id}`](https://huggingface.co/datasets/{hf_id}) | `{rev_short}` | `{main_sha}` | {note} |"
        )
    return "\n".join(lines) + "\n"


def _detect_json_indent(raw: str) -> int:
    for line in raw.splitlines()[1:20]:
        stripped = line.lstrip(" ")
        if stripped and len(line) > len(stripped):
            return len(line) - len(stripped)
    return 2


def sync_contribution_receipt(
    repo_root: Path,
    slug: str,
    revision: str = "main",
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Sync submission.json -> hf_revision and validation_report.json HF LFS hashes for a contribution."""
    repo_root = repo_root.resolve()
    cdir = repo_root / "contributions" / slug
    sub_path = cdir / "submission.json"
    rep_path = cdir / "validation_report.json"
    if not sub_path.exists() or not rep_path.exists():
        raise FileNotFoundError(f"Missing submission.json or validation_report.json in {cdir}")

    sub_raw = sub_path.read_text(encoding="utf-8")
    rep_raw = rep_path.read_text(encoding="utf-8")
    sub_indent = _detect_json_indent(sub_raw)
    rep_indent = _detect_json_indent(rep_raw)
    sub = json.loads(sub_raw)
    rep = json.loads(rep_raw)
    hf_id = str(sub.get("hf_dataset_id") or "").strip()
    if not hf_id:
        raise ValueError(f"{sub_path}: missing hf_dataset_id")

    resolved_token = _resolve_hf_token(hf_token)
    headers = _hf_headers(resolved_token)

    req_rev = revision.strip() or "main"
    if re.fullmatch(r"[0-9a-f]{40}", req_rev):
        target_sha = req_rev
    else:
        meta_req = urllib.request.Request(f"https://huggingface.co/api/datasets/{hf_id}", headers=headers)
        with urllib.request.urlopen(meta_req, timeout=15) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        target_sha = str(meta.get("sha") or "").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", target_sha):
            raise RuntimeError(f"Could not resolve 40-char HF commit SHA for {hf_id} (got {target_sha!r})")

    storage_format = str(
        rep.get("storage_format") or ("parquet" if rep.get("parquet_shards") else "jsonl_frames")
    )

    changed_shards: list[str] = []
    added_shards: list[str] = []
    removed_shards: list[str] = []

    if storage_format == "parquet":
        old_shards = list(rep.get("parquet_shards") or [])
        shard_roots = sorted(
            {
                str(s.get("path") or "").split("/", 1)[0]
                for s in old_shards
                if isinstance(s, dict) and "/" in str(s.get("path") or "")
            }
        ) or ["data"]
        remote_parquets: dict[str, dict[str, Any]] = {}
        for root_dir in shard_roots:
            sub_tree_url = f"https://huggingface.co/api/datasets/{hf_id}/tree/{target_sha}/{root_dir}?recursive=true"
            sub_tree = _fetch_hf_tree(sub_tree_url, timeout=20, hf_token=resolved_token)
            for item in sub_tree:
                if isinstance(item, dict) and str(item.get("path", "")).endswith(".parquet"):
                    remote_parquets[str(item["path"])] = item
        old_by_path = {str(s.get("path")): s for s in old_shards if isinstance(s, dict) and s.get("path")}

        new_shards: list[dict[str, Any]] = []
        seen: set[str] = set()
        for old in old_shards:
            spath = str(old.get("path") or "")
            if not spath:
                continue
            if spath not in remote_parquets:
                removed_shards.append(spath)
                continue
            seen.add(spath)
            item = remote_parquets[spath]
            lfs = item.get("lfs") or {}
            new_sha = str(lfs.get("oid") or old.get("sha256") or "")
            new_bytes = int(lfs.get("size") or item.get("size") or old.get("bytes") or 0)
            updated = dict(old)
            if new_sha and new_sha != old.get("sha256"):
                changed_shards.append(spath)
                updated["sha256"] = new_sha
                if new_bytes and "bytes" in updated:
                    updated["bytes"] = new_bytes
                elif new_bytes and "size_bytes" in updated:
                    updated["size_bytes"] = new_bytes
            new_shards.append(updated)

        for spath in sorted(remote_parquets):
            if spath in seen:
                continue
            item = remote_parquets[spath]
            lfs = item.get("lfs") or {}
            added_shards.append(spath)
            new_shards.append(
                {
                    "path": spath,
                    "bytes": int(lfs.get("size") or item.get("size") or 0),
                    "sha256": str(lfs.get("oid") or ""),
                }
            )
        rep["parquet_shards"] = new_shards
        rep_path.write_text(json.dumps(rep, indent=rep_indent, ensure_ascii=False) + "\n", encoding="utf-8")
    elif storage_format == "jsonl_frames":
        tree_url = f"https://huggingface.co/api/datasets/{hf_id}/tree/{target_sha}"
        tree = _fetch_hf_tree(tree_url, timeout=20, hf_token=resolved_token)
        by_path = {str(item.get("path")): item for item in tree if isinstance(item, dict)}
        if "rollouts.jsonl" in by_path:
            lfs = by_path["rollouts.jsonl"].get("lfs") or {}
            new_sha = str(lfs.get("oid") or "")
            if new_sha:
                hashes = dict(rep.get("hashes") or {})
                if hashes.get("rollouts_jsonl_sha256") != new_sha:
                    changed_shards.append("rollouts.jsonl")
                hashes["rollouts_jsonl_sha256"] = new_sha
                rep["hashes"] = hashes
                rep_path.write_text(json.dumps(rep, indent=rep_indent, ensure_ascii=False) + "\n", encoding="utf-8")

    # Insert hf_revision right after hf_dataset_id, preserve submitted_at, record updated_at,
    # and auto-record initial_episodes once so future in-place expansions never crowd out Scene Pioneer slots.
    old_rev = str(sub.get("hf_revision") or "")
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    reported_eps = int((rep.get("stats") or {}).get("episodes") or 0)
    preserved_initial_eps = (
        sub.get("initial_episodes")
        if isinstance(sub.get("initial_episodes"), int) and sub["initial_episodes"] >= 0
        else (reported_eps if reported_eps > 0 else None)
    )
    new_sub: dict[str, Any] = {}
    inserted_rev = False
    inserted_upd = False
    for k, v in sub.items():
        if k in {"hf_revision", "updated_at", "initial_episodes"}:
            continue
        new_sub[k] = v
        if k == "hf_dataset_id":
            new_sub["hf_revision"] = target_sha
            inserted_rev = True
        elif k == "submitted_at":
            new_sub["updated_at"] = today_utc
            if preserved_initial_eps is not None:
                new_sub["initial_episodes"] = preserved_initial_eps
            inserted_upd = True
    if not inserted_rev:
        new_sub["hf_revision"] = target_sha
    if not inserted_upd:
        new_sub["updated_at"] = today_utc
        if preserved_initial_eps is not None:
            new_sub["initial_episodes"] = preserved_initial_eps
    sub_path.write_text(json.dumps(new_sub, indent=sub_indent, ensure_ascii=False) + "\n", encoding="utf-8")

    # Keep the receipt matching the submission.json that was just rewritten.
    if isinstance(rep.get("hashes"), dict) and rep["hashes"].get("submission_json_sha256"):
        rep["hashes"]["submission_json_sha256"] = hashlib.sha256(sub_path.read_bytes()).hexdigest()
        rep_path.write_text(json.dumps(rep, indent=rep_indent, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "slug": slug,
        "hf_dataset_id": hf_id,
        "old_hf_revision": old_rev or "main (unpinned)",
        "new_hf_revision": target_sha,
        "storage_format": storage_format,
        "changed_shards": changed_shards,
        "added_shards": added_shards,
        "removed_shards": removed_shards,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hf_health_patrol.py",
        description="Maintainer HF remote health patrol and lightweight receipt sync tool.",
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--slug", type=str, default=None, help="Patrol a single contribution slug")
    parser.add_argument("--sync", type=str, default=None, help="Sync hf_revision & shard SHA256s for <slug>")
    parser.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Target HF revision (40-char SHA or 'main') when using --sync",
    )
    parser.add_argument("--allow-private-hf", action="store_true")
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--fail-on-broken",
        action="store_true",
        help="Exit non-zero if any dataset is UNREACHABLE or LOCAL_ERROR (drift/updates never fail)",
    )
    args = parser.parse_args(argv)

    if args.sync:
        summary = sync_contribution_receipt(args.repo_root, args.sync, revision=args.revision)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    report = run_patrol(
        args.repo_root,
        slug=args.slug,
        allow_private_hf=True if args.allow_private_hf else None,
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.markdown:
        print(format_patrol_markdown(report), end="")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.fail_on_broken and (
        report["counts"].get("UNREACHABLE", 0) > 0 or report["counts"].get("LOCAL_ERROR", 0) > 0
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
