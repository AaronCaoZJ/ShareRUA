"""Compile portal/registry/ + contributions/* into portal/site/data/catalog.{json,js}."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from portal.scripts.registry import load_registry, load_verified_registry
from datakit.scripts.build_review import REVIEW_PAYLOAD_RE, _sample_turn_indices, render_review_html, rerender_review_html
from datakit.scripts.validate import (
    TURN_HIST_BUCKETS,
    classify_action_space_kind,
    compute_action_dim,
    hf_preview_download_url,
    hf_preview_filename,
    resolve_environment_domain,
)

FEATURED_SHOWCASE_SLUGS: tuple[tuple[str, str], ...] = (
    ("b3-teleop-cotfilling", "SmartMore B3 · Real Bimanual"),
    ("robodojo-fable5-code-agent-rollouts", "RoboDojo · Code Agent"),
    ("rua-datumwell", "DROID Franka · Real"),
    ("rua-pear", "LIBERO · Multi-View Sim"),
    ("rua-yam", "YAM · Real Bimanual"),
    ("efe_trajectories", "EFE · Coding Agent"),
)


def _normalize_showcase_episode(
    ep_raw: dict[str, Any],
    *,
    label: str,
    contract: dict[str, Any],
    dataset_entry: dict[str, Any],
    max_turns: int = 12,
) -> dict[str, Any]:
    """Normalize both standard build_review.py episodes and legacy custom-key payloads for the showcase viewer."""
    ep = dict(ep_raw)
    raw_turns = list(ep.get("turns") or [])
    orig_total = int(ep.get("total_turns") or ep.get("num_turns") or len(raw_turns))
    if len(raw_turns) > max_turns:
        idxs = _sample_turn_indices(len(raw_turns), max_turns)
        raw_turns = [raw_turns[i] for i in idxs]

    norm_turns: list[dict[str, Any]] = []
    for idx, t_raw in enumerate(raw_turns):
        t = dict(t_raw) if isinstance(t_raw, dict) else {}
        t_num = t.get("turn_number")
        if not isinstance(t_num, int):
            t_num = idx + 1
        asst_idx = t.get("assistant_msg_index")
        if not isinstance(asst_idx, int):
            asst_idx = idx * 2 + 2
        supervised = bool(t["supervised"]) if "supervised" in t else True
        rationale = t.get("rationale")
        if rationale is None and "cot" in t and isinstance(t.get("cot"), str) and t["cot"].strip():
            rationale = t["cot"].strip()
        r_words = t.get("rationale_words")
        if not isinstance(r_words, int):
            r_words = len(rationale.split()) if isinstance(rationale, str) and rationale.strip() else 0
        action_val = t.get("action")
        if isinstance(action_val, (list, dict)):
            action_val = json.dumps(action_val, ensure_ascii=False, indent=2)
        elif action_val is None:
            action_val = ""
        else:
            action_val = str(action_val)
        t["turn_number"] = t_num
        t["assistant_msg_index"] = asst_idx
        t["supervised"] = supervised
        t["rationale"] = rationale
        t["rationale_words"] = r_words
        t["action"] = action_val
        t.setdefault("user_text", "")
        t.setdefault("images", [])
        t.setdefault("raw_messages", [])
        norm_turns.append(t)

    meta = dict(ep.get("meta") or {}) if isinstance(ep.get("meta"), dict) else {}
    if not meta.get("split") and dataset_entry.get("dataset_split") in {"train", "eval"}:
        meta["split"] = dataset_entry["dataset_split"]
    if not meta.get("outcome_tier") and dataset_entry.get("outcome_tier") in {"success_complete", "goal_directed_partial"}:
        meta["outcome_tier"] = dataset_entry["outcome_tier"]
    if "success" not in meta and meta.get("outcome_tier") == "success_complete":
        meta["success"] = True

    ep["uid"] = str(ep.get("uid") or f"{dataset_entry.get('slug', 'ep')}_0")
    ep["task"] = str(ep.get("task") or ep.get("instruction") or dataset_entry.get("title") or ep["uid"])
    ep["meta"] = meta
    ep["turns"] = norm_turns
    ep["num_turns"] = orig_total
    ep["total_turns"] = orig_total
    ep["supervised_turns"] = int(ep.get("supervised_turns")) if isinstance(ep.get("supervised_turns"), int) else sum(
        1 for t in norm_turns if t["supervised"]
    )
    ep["source_label"] = label
    ep["contract"] = contract
    return ep


def _build_featured_showcase(
    reviews_dir: Path,
    contracts_dir: Path,
    datasets: list[dict[str, Any]],
    max_items: int = 5,
    max_turns: int = 12,
) -> str | None:
    """Combine 1 curated episode from up to 5 distinct real datasets into one lightweight showcase HTML."""
    by_slug = {d["slug"]: d for d in datasets if not d.get("is_example")}
    picked_eps: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()

    candidates: list[tuple[str, str]] = list(FEATURED_SHOWCASE_SLUGS)
    for d in datasets:
        if not d.get("is_example") and d["slug"] not in {s for s, _ in candidates}:
            candidates.append((d["slug"], str(d.get("title") or d["slug"])))

    for slug, label in candidates:
        if len(picked_eps) >= max_items:
            break
        if slug in seen_slugs or slug not in by_slug:
            continue
        rev_file = reviews_dir / f"{slug}.html"
        if not rev_file.exists() or rev_file.stat().st_size < 1024:
            continue
        try:
            html_txt = rev_file.read_text(encoding="utf-8", errors="ignore")
            m = REVIEW_PAYLOAD_RE.search(html_txt)
            if not m:
                continue
            pl = json.loads(m.group(1).replace("<\\/", "</"))
            eps = pl.get("episodes") or []
            if not eps:
                continue
            contract = pl.get("contract") if isinstance(pl.get("contract"), dict) and pl.get("contract") else {}
            if not contract:
                cfile = contracts_dir / f"{slug}.json"
                if cfile.exists():
                    contract = json.loads(cfile.read_text(encoding="utf-8"))
            ep = _normalize_showcase_episode(
                eps[0],
                label=label,
                contract=contract,
                dataset_entry=by_slug[slug],
                max_turns=max_turns,
            )
            picked_eps.append(ep)
            seen_slugs.add(slug)
        except Exception:
            continue

    if not picked_eps:
        return None

    payload = {
        "meta": {
            "title": "ShareRUA Featured Real Trajectories",
            "benchmark_id": "multi_benchmark",
            "embodiment": "multi_embodiment",
            "validation_status": "PASS",
            "dataset_split": "train",
            "is_showcase": True,
            "cameras": [],
            "control_mode": "multi",
            "action_dim": 0,
            "action_frame": "per_dataset",
        },
        "stats": {
            "total_episodes": len(picked_eps),
            "total_supervised_turns": sum(int(e.get("supervised_turns") or len(e.get("turns") or [])) for e in picked_eps),
            "cameras_declared": 0,
            "unique_layouts": len(picked_eps),
            "avg_rationale_words": 0,
        },
        "contract": picked_eps[0].get("contract") or {},
        "episodes": picked_eps,
    }
    out_file = reviews_dir / "_featured_showcase.html"
    out_file.write_text(
        render_review_html("ShareRUA Featured Trajectories", payload),
        encoding="utf-8",
    )
    return "reviews/_featured_showcase.html"


def _publish_review(untrusted_html: str, dest: Path) -> None:
    """Write a preview onto the portal origin, keeping only its data and never its own markup or scripts."""
    safe_html = rerender_review_html(untrusted_html)
    if safe_html is None:
        raise ValueError("no usable ShareRUA PAYLOAD block; the page is not published as-is")
    dest.write_text(safe_html, encoding="utf-8")


def _hf_fetch_headers() -> dict[str, str]:
    headers = {"User-Agent": "sharerua-site-builder/0.1"}
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


RANKING_SCHEMA_VERSION = "sharerua.ranking.v3"
SCENE_PIONEER_EPISODE_LIMIT = 1000
SCENE_PIONEER_BONUS = 0.5
STANDARD_TURNS_PER_EPISODE = 20.0
MAX_EFFECTIVE_TURNS_PER_EPISODE = 120.0
LAYOUT_LOG_REF = 1000.0
DEFAULT_ORG_LABEL = "Independent Contributors"
GITHUB_REPO_SLUG = "rua-index/ShareRUA"
_PR_MERGE_RE = re.compile(r"Merge pull request #(\d+)\b")
_PR_SQUASH_RE = re.compile(r"\(#(\d+)\)\s*$")
_PR_URL_NUM_RE = re.compile(r"/pull/(\d+)(?:/|$)")


def _detect_pr_info(repo_root: Path, slug: str, cert: dict[str, Any]) -> tuple[int | None, str | None]:
    """Detect the GitHub PR number & URL for a merged contribution (verified.json override or git log)."""
    explicit_url = str(cert.get("pr_url") or "").strip()
    raw_num = cert.get("pr_number")
    pr_num: int | None = None
    if isinstance(raw_num, int) and raw_num > 0:
        pr_num = raw_num
    elif isinstance(raw_num, str) and raw_num.strip().isdigit():
        pr_num = int(raw_num.strip())
    if pr_num is None and explicit_url:
        m = _PR_URL_NUM_RE.search(explicit_url)
        if m:
            pr_num = int(m.group(1))
    if pr_num is not None or explicit_url:
        url = explicit_url or f"https://github.com/{GITHUB_REPO_SLUG}/pull/{pr_num}"
        return pr_num, url

    if not (repo_root / ".git").exists():
        return None, None

    rel_target = f"contributions/{slug}/submission.json"
    # Prefer --first-parent --reverse (oldest PR on main first) so follow-up edit PRs or
    # side-branch commits mentioning "(#N)" do not shadow the original submission PR.
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "log", "--first-parent", "--reverse", "--format=%s", "--", rel_target],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            for raw_ln in res.stdout.splitlines():
                subj = raw_ln.strip()
                if not subj:
                    continue
                m = _PR_MERGE_RE.search(subj) or _PR_SQUASH_RE.search(subj)
                if m:
                    num = int(m.group(1))
                    return num, f"https://github.com/{GITHUB_REPO_SLUG}/pull/{num}"
        # Fallback for branches where main was merged into a feature branch.
        res2 = subprocess.run(
            ["git", "-C", str(repo_root), "log", "--full-history", "--reverse", "--format=%s", "--", rel_target],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res2.returncode == 0 and res2.stdout:
            subjects = [ln.strip() for ln in res2.stdout.splitlines() if ln.strip()]
            for subj in subjects:
                m = _PR_MERGE_RE.search(subj)
                if m:
                    num = int(m.group(1))
                    return num, f"https://github.com/{GITHUB_REPO_SLUG}/pull/{num}"
            for subj in subjects:
                m = _PR_SQUASH_RE.search(subj)
                if m:
                    num = int(m.group(1))
                    return num, f"https://github.com/{GITHUB_REPO_SLUG}/pull/{num}"
    except Exception:
        pass
    return None, None


def _normalize_org_name(raw: Any) -> str:
    cleaned = " ".join(str(raw or "").strip().split())
    return cleaned or DEFAULT_ORG_LABEL


def _classify_origin_bucket(entry: dict[str, Any]) -> tuple[str, float]:
    """Return (origin_bucket, origin_multiplier) for transparent ranking & anti-split aggregation."""
    source_suite = str(entry.get("source_suite") or "")
    env_domain = str(entry.get("environment_domain") or "")
    bid = str(entry.get("benchmark_id") or "")
    ctype = str(entry.get("contribution_type") or "new_dataset")
    data_origin = str(entry.get("data_origin") or "other")
    source_track = str(entry.get("source_track") or "offline_demo_converted")
    outcome_tier = str(entry.get("outcome_tier") or "")
    is_real = source_suite == "RealWorld" or env_domain == "real_world" or bid.startswith("real_")

    if ctype == "keyframe_rationale_augmentation":
        bucket, mult = "cot_augmentation", 0.6
    elif ctype == "public_dataset_conversion" or data_origin == "public_dataset_conversion":
        bucket, mult = "public_conversion", 0.7
    elif is_real:
        if outcome_tier == "goal_directed_partial":
            bucket, mult = "real_partial", 1.5
        else:
            bucket, mult = "real_complete", 2.5
    elif source_track == "native_agentic" or data_origin in {"evaluation_rollout", "rl_rollout"}:
        bucket, mult = "sim_agentic", 1.5
    else:
        bucket, mult = "sim_demo", 1.0

    if ctype == "replacement_dataset":
        mult *= 1.15
    return bucket, mult


def _quality_multiplier(entry: dict[str, Any]) -> float:
    cot_source = str(entry.get("cot_source") or "none")
    if cot_source in {"native", "online_policy"}:
        cot_factor = 1.2
    elif cot_source == "retrospective_synthetic":
        cot_factor = 1.1
    else:
        cot_factor = 1.0
    storage_format = str(entry.get("storage_format") or "jsonl_frames")
    format_factor = 0.95 if storage_format == "jsonl_frames" else 1.0
    return cot_factor * format_factor


def _is_lightweight_index(entry: dict[str, Any]) -> bool:
    storage_format = str(entry.get("storage_format") or "jsonl_frames")
    validation_scope = str(
        entry.get("validation_scope") or ("sample_verified" if storage_format == "custom_adapter" else "full")
    )
    return storage_format == "custom_adapter" or validation_scope == "sample_verified"


def _compute_full_base_scale(
    eff_episodes: float, total_episodes: int, total_turns: int, total_layouts: int
) -> float:
    """Compute transparent base_scale balancing episode breadth, multi-turn depth, and real layout diversity."""
    if eff_episodes <= 0.0 or total_episodes <= 0:
        return 0.0
    avg_turns_eff = max(1.0, min(MAX_EFFECTIVE_TURNS_PER_EPISODE, total_turns / float(total_episodes)))
    turn_scale_factor = 0.5 + 0.5 * math.sqrt(avg_turns_eff / STANDARD_TURNS_PER_EPISODE)
    if total_layouts > 0:
        ratio = min(float(total_layouts), float(total_episodes)) / float(total_episodes)
        diversity_factor = (
            1.0
            + 0.15 * min(1.0, math.log1p(float(total_layouts)) / math.log1p(LAYOUT_LOG_REF))
            + 0.10 * math.sqrt(ratio)
        )
    else:
        diversity_factor = 1.0
    return 10.0 * math.sqrt(eff_episodes) * turn_scale_factor * diversity_factor


def compute_dataset_score(entry: dict[str, Any], *, pioneer_eps: int = 0) -> dict[str, Any]:
    """Compute transparent sharerua.ranking.v3 dataset credit (see datakit/docs/credit-and-ranking.md)."""
    episodes = max(0, int(entry.get("episodes", 0)))
    turns = max(0, int(entry.get("supervised_turns", 0)))
    layouts = max(0, int(entry.get("unique_layouts", 0)))
    is_lightweight_index = _is_lightweight_index(entry)

    if episodes <= 0:
        return {
            "score": 0.0,
            "base_scale": 0.0,
            "origin_multiplier": 1.0,
            "quality_multiplier": 1.0,
            "pioneer_episodes": 0,
            "pioneer_multiplier": 1.0,
        }

    if is_lightweight_index:
        base_scale = 8.0 + 2.0 * math.sqrt(float(min(episodes, 25)))
    else:
        base_scale = _compute_full_base_scale(float(episodes), episodes, turns, layouts)

    _, origin_mult = _classify_origin_bucket(entry)
    quality_mult = _quality_multiplier(entry)

    if is_lightweight_index:
        eff_pioneer_eps = 0
        pioneer_mult = 1.0
    else:
        eff_pioneer_eps = max(0, min(int(pioneer_eps), episodes))
        pioneer_mult = 1.0 + SCENE_PIONEER_BONUS * (eff_pioneer_eps / float(episodes))

    score = round(base_scale * origin_mult * quality_mult * pioneer_mult, 2)
    return {
        "score": score,
        "base_scale": round(base_scale, 4),
        "origin_multiplier": round(origin_mult, 4),
        "quality_multiplier": round(quality_mult, 4),
        "pioneer_episodes": eff_pioneer_eps,
        "pioneer_multiplier": round(pioneer_mult, 4),
    }


def compute_aggregated_member_score(entries_with_divisors: list[tuple[dict[str, Any], float]]) -> float:
    """Aggregate active datasets for one contributor or org without penalizing in-place updates vs split PRs.

    Full-standard datasets sharing the same benchmark_id are aggregated BEFORE applying
    sqrt(episodes), with episode-weighted origin and quality multipliers, so splitting a scene into
    multiple PRs (including complete vs partial splits on the same robot) never inflates scores—while
    multi-benchmark contributions still add independently. For a single dataset in a bucket, this
    reduces identically to dataset_score / sqrt(divisor).
    """
    full_buckets: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    lightweight_by_repo: dict[str, float] = {}

    for entry, divisor in entries_with_divisors:
        div = max(1.0, float(divisor))
        eps = max(0, int(entry.get("episodes", 0)))
        if eps <= 0:
            continue
        if _is_lightweight_index(entry):
            share = float(entry.get("ranking_score", 0.0)) / math.sqrt(float(div))
            repo_key = str(entry.get("hf_dataset_id") or entry.get("slug") or "")
            lightweight_by_repo[repo_key] = max(lightweight_by_repo.get(repo_key, 0.0), share)
        else:
            key = str(entry.get("benchmark_id") or "custom")
            full_buckets[key].append((entry, div))

    total = sum(lightweight_by_repo.values())
    for items in full_buckets.values():
        if len(items) == 1:
            entry, div = items[0]
            total += float(entry.get("ranking_score", 0.0)) / math.sqrt(float(div))
            continue
        total_eps = 0
        total_eff_eps = 0.0
        total_turns = 0
        total_layouts = 0
        weighted_origin = 0.0
        weighted_quality = 0.0
        total_pioneer_eps = 0
        for entry, div in items:
            eps = max(0, int(entry.get("episodes", 0)))
            turns = max(0, int(entry.get("supervised_turns", 0)))
            layouts = max(0, int(entry.get("unique_layouts", 0)))
            _, o_mult = _classify_origin_bucket(entry)
            q_mult = _quality_multiplier(entry)
            p_eps = max(0, min(int(entry.get("pioneer_episodes", 0)), eps))

            total_eps += eps
            total_eff_eps += float(eps) / float(div)
            total_turns += turns
            total_layouts += layouts
            weighted_origin += o_mult * eps
            weighted_quality += q_mult * eps
            total_pioneer_eps += p_eps

        if total_eps <= 0 or total_eff_eps <= 0.0:
            continue
        base_scale = _compute_full_base_scale(total_eff_eps, total_eps, total_turns, total_layouts)
        origin_mult = weighted_origin / float(total_eps)
        quality_mult = weighted_quality / float(total_eps)
        pioneer_cap = min(total_pioneer_eps, total_eps)
        pioneer_mult = 1.0 + SCENE_PIONEER_BONUS * (pioneer_cap / float(total_eps))
        total += base_scale * origin_mult * quality_mult * pioneer_mult

    return round(total, 2)


def _aggregate_dashboard(items: list[dict[str, Any]]) -> dict[str, Any]:
    pass_items = [d for d in items if d.get("validation_status") == "PASS" and not d.get("is_superseded")]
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


DUAL_AFFILIATION_WEIGHT = 0.8
DUAL_AFFILIATION_DIVISOR = 1.0 / (DUAL_AFFILIATION_WEIGHT ** 2)
ORG_ALIASES: dict[str, str] = {
    "starvla": "StarVLA Community",
}


def _split_org_names(raw: Any) -> list[str]:
    text = re.sub(r"\s+", " ", str(raw or "").strip())
    if not text:
        return ["Independent Contributors"]
    parts = [p.strip() for p in text.split("/") if p.strip()]
    if not parts:
        return ["Independent Contributors"]
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        canonical = ORG_ALIASES.get(p.lower(), p)
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            out.append(canonical)
    return out


def _normalize_team_members(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw:
        if isinstance(item, str):
            name = item.strip()
            if name:
                out.append({"name": name})
        elif isinstance(item, dict):
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            entry: dict[str, str] = {"name": name}
            for k in ("github", "hf", "role"):
                val = str(item.get(k) or "").strip()
                if val:
                    entry[k] = val
            out.append(entry)
    return out


def _merge_team_members(existing: list[dict[str, str]], incoming: list[dict[str, str]]) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = list(existing)
    seen_gh: dict[str, int] = {}
    seen_name: dict[str, int] = {}
    for idx, m in enumerate(merged):
        if m.get("github"):
            seen_gh[m["github"].lower()] = idx
        seen_name[m["name"].lower()] = idx
    for m in incoming:
        gh_key = m.get("github", "").lower()
        n_key = m["name"].lower()
        hit = seen_gh.get(gh_key) if gh_key else None
        if hit is None:
            hit = seen_name.get(n_key)
        if hit is not None:
            for k in ("github", "hf", "role"):
                if not merged[hit].get(k) and m.get(k):
                    merged[hit][k] = m[k]
        else:
            idx = len(merged)
            merged.append(dict(m))
            if gh_key:
                seen_gh[gh_key] = idx
            seen_name[n_key] = idx
    return merged


def _load_teams_registry(repo_root: Path) -> dict[str, list[dict[str, str]]]:
    teams_file = repo_root / "portal" / "registry" / "teams.json"
    if not teams_file.exists():
        return {}
    try:
        raw = json.loads(teams_file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    teams = raw.get("teams") if isinstance(raw, dict) else None
    if not isinstance(teams, dict):
        return {}
    out: dict[str, list[dict[str, str]]] = {}
    for team_name, meta in teams.items():
        if not isinstance(team_name, str) or not team_name.strip():
            continue
        members_raw = meta.get("members") if isinstance(meta, dict) else meta
        norm = _normalize_team_members(members_raw)
        if norm:
            out[team_name.strip().lower()] = norm
    return out


def build_site_catalog(repo_root: Path, fetch_reviews: bool = False, *, fetch_impact: bool = False) -> dict[str, Any]:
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
    teams_by_key = _load_teams_registry(repo_root)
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
            reg_suite = benchmarks_by_id[bid]["source_suite"] if bid in benchmarks_by_id else None
            env_domain = resolve_environment_domain(submission, reg_suite)
            if reg_suite:
                source_suite = reg_suite
            elif env_domain == "real_world":
                source_suite = "RealWorld"
            else:
                source_suite = "Custom"
            action_kind = classify_action_space_kind(contract)
            raw_action_dim = compute_action_dim(contract)
            eff_action_dim = 0 if (action_kind in {"tool_code", "discrete"} and raw_action_dim <= 1) else raw_action_dim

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

            hf_rev = str(submission.get("hf_revision") or "").strip() or "main"
            dest_rev = reviews_dir / f"{slug}.html"
            review_rel: str | None = None
            if is_example and submission.get("review_html_path"):
                example_rev = (repo_root / str(submission["review_html_path"])).resolve()
                if example_rev.exists():
                    _publish_review(example_rev.read_text(encoding="utf-8"), dest_rev)
                    review_rel = f"reviews/{slug}.html"
            elif fetch_reviews and preview_name and not is_example:
                candidate_revs = [hf_rev] if hf_rev == "main" else [hf_rev, "main"]
                fetch_headers = _hf_fetch_headers()
                last_exc: Exception | None = None
                resolve_url = f"https://huggingface.co/datasets/{hf_id}/resolve/{hf_rev}/{preview_name}"
                for rev_try in candidate_revs:
                    resolve_url = f"https://huggingface.co/datasets/{hf_id}/resolve/{rev_try}/{preview_name}"
                    for _attempt in range(2):
                        try:
                            req = urllib.request.Request(resolve_url, headers=fetch_headers)
                            with urllib.request.urlopen(req, timeout=30) as resp:
                                raw_html = resp.read().decode("utf-8", errors="replace")
                            _publish_review(raw_html, dest_rev)
                            review_rel = f"reviews/{slug}.html"
                            last_exc = None
                            break
                        except Exception as exc:
                            last_exc = exc
                    if review_rel is not None:
                        break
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
                    try:
                        _publish_review(ws_rev.read_text(encoding="utf-8", errors="replace"), dest_rev)
                        review_rel = f"reviews/{slug}.html"
                    except ValueError as exc:
                        print(f"WARNING: skipped local preview for {slug} ({ws_rev}): {exc}", file=sys.stderr)
                elif dest_rev.exists() and dest_rev.stat().st_size > 0:
                    review_rel = f"reviews/{slug}.html"

            hf_review_url = (
                hf_preview_download_url(hf_id, hf_rev)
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
            pr_number, pr_url = (None, None) if is_example else _detect_pr_info(repo_root, slug, cert)
            raw_notice = cert.get("quality_notice") if (not is_example and isinstance(cert.get("quality_notice"), dict)) else None
            quality_notice = (
                {
                    "summary": str(raw_notice.get("summary") or "").strip(),
                    "discussion_url": str(raw_notice.get("discussion_url") or "").strip(),
                }
                if raw_notice and str(raw_notice.get("summary") or "").strip()
                else None
            )

            raw_declared_eps = dmeta.get("declared_total_episodes")
            declared_total_eps = (
                int(raw_declared_eps)
                if isinstance(raw_declared_eps, int) and not isinstance(raw_declared_eps, bool) and raw_declared_eps > 0
                else 0
            )
            entry = {
                "slug": slug,
                "title": submission.get("title", slug),
                "summary": submission.get("summary", ""),
                "benchmark_id": bid,
                "source_suite": source_suite,
                "environment_domain": env_domain,
                "contribution_type": ctype,
                "source_track": submission.get("source_track", "offline_demo_converted"),
                "cot_source": submission.get("cot_source", "none"),
                "dataset_meta": dmeta,
                "data_origin": str(dmeta.get("data_origin") or "other"),
                "rollout_method": str(dmeta.get("rollout_method") or dmeta.get("policy_or_agent") or ""),
                "cot_pattern": str(dmeta.get("cot_pattern") or ""),
                "execution_paradigm": str(dmeta.get("execution_paradigm") or contract.get("execution_paradigm") or ""),
                "trace_fidelity": str(dmeta.get("trace_fidelity") or ""),
                "outcome_tier": str(dmeta.get("outcome_tier") or ""),
                "dataset_split": str(
                    submission.get("dataset_split")
                    or ("example" if is_example else ("train" if bool(submission.get("training_eligible", True)) else "eval"))
                ),
                "training_eligible": bool(submission.get("training_eligible", True)),
                "is_example": is_example,
                "hf_dataset_id": hf_id,
                "hf_revision": str(submission.get("hf_revision") or "").strip(),
                "hf_review_url": hf_review_url,
                "pr_number": pr_number,
                "pr_url": pr_url,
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
                "updated_at": str(submission.get("updated_at") or "").strip(),
                "_pioneer_episode_cap": (
                    int(cert["pioneer_episodes_cap"])
                    if isinstance(cert.get("pioneer_episodes_cap"), int) and cert["pioneer_episodes_cap"] >= 0
                    else (
                        int(submission["initial_episodes"])
                        if isinstance(submission.get("initial_episodes"), int) and submission["initial_episodes"] >= 0
                        else None
                    )
                ),
                "contributors": submission.get("contributors", []),
                "embodiment": contract.get("embodiment", "unknown"),
                "cameras": [c.get("id") for c in contract.get("cameras", []) if isinstance(c, dict)],
                "control_mode": contract.get("action_spec", {}).get("control_mode", ""),
                "action_kind": action_kind,
                "action_dim": eff_action_dim,
                "action_frame": contract.get("action_spec", {}).get("coordinate_frame", ""),
                "validation_status": report.get("status", "UNVALIDATED"),
                "storage_format": storage_format,
                "validation_scope": validation_scope,
                "has_converter": has_converter,
                "converter_url": converter_url,
                "episodes": int(stats.get("episodes", 0)),
                "declared_total_episodes": declared_total_eps,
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

    # Per-scene cold-start pioneer window: first 1,000 active full-standard episodes
    # per benchmark_id (chronologically by submitted_at, then slug) earn the pioneer bonus.
    pioneer_candidates = [
        d
        for d in datasets
        if not d["is_example"]
        and d["validation_status"] == "PASS"
        and not d["is_superseded"]
        and d.get("storage_format") != "custom_adapter"
        and d.get("validation_scope") != "sample_verified"
    ]
    pioneer_candidates.sort(key=lambda d: (str(d.get("submitted_at") or "").strip() or "9999-99-99", str(d["slug"])))
    scene_seen_eps: dict[str, int] = defaultdict(int)
    pioneer_eps_by_slug: dict[str, int] = {}
    for d in pioneer_candidates:
        bid = str(d["benchmark_id"])
        prior = scene_seen_eps[bid]
        eps = max(0, int(d["episodes"]))
        cap_override = d.get("_pioneer_episode_cap")
        eligible_eps = min(eps, cap_override) if isinstance(cap_override, int) else eps
        pioneer_eps = max(0, min(SCENE_PIONEER_EPISODE_LIMIT - prior, eligible_eps))
        scene_seen_eps[bid] = prior + pioneer_eps
        pioneer_eps_by_slug[d["slug"]] = pioneer_eps

    for d in datasets:
        d.pop("_pioneer_episode_cap", None)
        if not d["is_example"] and d["validation_status"] == "PASS" and not d["is_superseded"]:
            score_info = compute_dataset_score(d, pioneer_eps=pioneer_eps_by_slug.get(d["slug"], 0))
            d["ranking_score"] = score_info["score"]
            d["pioneer_episodes"] = score_info["pioneer_episodes"]
            d["pioneer_multiplier"] = score_info["pioneer_multiplier"]
            d["is_scene_pioneer"] = score_info["pioneer_episodes"] > 0
        else:
            d["ranking_score"] = 0.0
            d["pioneer_episodes"] = 0
            d["pioneer_multiplier"] = 1.0
            d["is_scene_pioneer"] = False

    org_board: dict[str, dict[str, Any]] = {}

    for entry in datasets:
        is_example = entry["is_example"]
        bid = entry["benchmark_id"]
        ctype = entry["contribution_type"]
        if not is_example and entry["validation_status"] == "PASS":
            is_active = not entry["is_superseded"]
            if bid in benchmarks_by_id and is_active:
                b = benchmarks_by_id[bid]
                b["contributed_datasets"] += 1
                b["contributed_episodes"] += entry["episodes"]
                b["contributed_supervised_turns"] += entry["supervised_turns"]
                if b["status"] == "wanted":
                    b["status"] = "collecting"

            unique_people: list[tuple[str, dict[str, Any]]] = []
            seen_person_keys: set[str] = set()
            for person in entry["contributors"]:
                if not isinstance(person, dict):
                    continue
                raw_key = (person.get("github") or person.get("hf") or person.get("name", "")).strip()
                norm_key = raw_key.lower()
                if not norm_key or norm_key in seen_person_keys:
                    continue
                seen_person_keys.add(norm_key)
                unique_people.append((norm_key, person))

            is_real = entry["source_suite"] == "RealWorld" or entry.get("environment_domain") == "real_world" or bid.startswith("real_")
            has_cot = str(entry.get("cot_source") or "none") != "none"
            is_parquet = entry.get("storage_format") == "parquet"
            is_sample_only_entry = _is_lightweight_index(entry)
            n_authors = max(1, len(unique_people))

            org_members_on_entry: dict[str, tuple[str, list[tuple[str, str]]]] = {}
            has_dual_affiliation = False
            for norm_key, person in unique_people:
                display_name = str(person.get("name") or person.get("github") or person.get("hf") or norm_key).strip()
                rec = contributor_board.setdefault(
                    norm_key,
                    {
                        "name": display_name,
                        "github": person.get("github", ""),
                        "hf": person.get("hf", ""),
                        "affiliation": person.get("affiliation", ""),
                        "datasets": 0,
                        "full_verified_datasets": 0,
                        "sample_verified_datasets": 0,
                        "episodes": 0,
                        "declared_total_episodes": 0,
                        "supervised_turns": 0,
                        "unique_layouts": 0,
                        "real_robot_episodes": 0,
                        "pioneer_episodes": 0,
                        "pioneer_scenes": [],
                        "has_real_robot": False,
                        "has_parquet": False,
                        "has_cot": False,
                        "historical_superseded_datasets": 0,
                        "_active_entries": [],
                        "contribution_score": 0.0,
                        "contribution_types": [],
                        "team_members": [],
                    },
                )
                if not rec["github"] and person.get("github"):
                    rec["github"] = person.get("github", "")
                if not rec["hf"] and person.get("hf"):
                    rec["hf"] = person.get("hf", "")
                if not rec["affiliation"] and person.get("affiliation"):
                    rec["affiliation"] = person.get("affiliation", "")
                sub_members = _normalize_team_members(person.get("members"))
                if sub_members:
                    rec["team_members"] = _merge_team_members(rec["team_members"], sub_members)
                if ctype not in rec["contribution_types"]:
                    rec["contribution_types"].append(ctype)

                if is_active:
                    rec["datasets"] += 1
                    if is_sample_only_entry:
                        rec["sample_verified_datasets"] += 1
                    else:
                        rec["full_verified_datasets"] += 1
                    rec["episodes"] += entry["episodes"]
                    if entry.get("declared_total_episodes", 0) > entry["episodes"]:
                        rec["declared_total_episodes"] += entry["declared_total_episodes"]
                    rec["supervised_turns"] += entry["supervised_turns"]
                    rec["unique_layouts"] += entry["unique_layouts"]
                    rec["_active_entries"].append((entry, n_authors))
                    if is_real:
                        rec["real_robot_episodes"] += entry["episodes"]
                        rec["has_real_robot"] = True
                    if is_parquet:
                        rec["has_parquet"] = True
                    if has_cot:
                        rec["has_cot"] = True
                    if entry["is_scene_pioneer"]:
                        rec["pioneer_episodes"] += entry["pioneer_episodes"]
                        if bid not in rec["pioneer_scenes"]:
                            rec["pioneer_scenes"].append(bid)
                else:
                    rec["historical_superseded_datasets"] += 1

                org_names = _split_org_names(person.get("affiliation"))
                if len(org_names) > 1:
                    has_dual_affiliation = True
                for org_display in org_names:
                    org_key = org_display.lower()
                    if org_key not in org_members_on_entry:
                        org_members_on_entry[org_key] = (org_display, [])
                    org_members_on_entry[org_key][1].append((norm_key, display_name))

            k_orgs = max(1, len(org_members_on_entry))
            org_divisor: float = (
                DUAL_AFFILIATION_DIVISOR if (has_dual_affiliation and k_orgs == 2) else float(k_orgs)
            )
            for org_key, (org_display, member_pairs) in org_members_on_entry.items():
                orec = org_board.setdefault(
                    org_key,
                    {
                        "affiliation": org_display,
                        "datasets": 0,
                        "full_verified_datasets": 0,
                        "sample_verified_datasets": 0,
                        "episodes": 0,
                        "declared_total_episodes": 0,
                        "supervised_turns": 0,
                        "unique_layouts": 0,
                        "real_robot_episodes": 0,
                        "pioneer_episodes": 0,
                        "pioneer_scenes": [],
                        "has_real_robot": False,
                        "has_parquet": False,
                        "has_cot": False,
                        "historical_superseded_datasets": 0,
                        "_active_entries": [],
                        "contribution_score": 0.0,
                        "contribution_types": [],
                        "_member_keys": set(),
                        "members": [],
                        "member_count": 0,
                    },
                )
                for m_key, m_name in member_pairs:
                    if m_key not in orec["_member_keys"]:
                        orec["_member_keys"].add(m_key)
                        orec["members"].append(m_name)
                if ctype not in orec["contribution_types"]:
                    orec["contribution_types"].append(ctype)

                if is_active:
                    orec["datasets"] += 1
                    if is_sample_only_entry:
                        orec["sample_verified_datasets"] += 1
                    else:
                        orec["full_verified_datasets"] += 1
                    orec["episodes"] += entry["episodes"]
                    if entry.get("declared_total_episodes", 0) > entry["episodes"]:
                        orec["declared_total_episodes"] += entry["declared_total_episodes"]
                    orec["supervised_turns"] += entry["supervised_turns"]
                    orec["unique_layouts"] += entry["unique_layouts"]
                    orec["_active_entries"].append((entry, org_divisor))
                    if is_real:
                        orec["real_robot_episodes"] += entry["episodes"]
                        orec["has_real_robot"] = True
                    if is_parquet:
                        orec["has_parquet"] = True
                    if has_cot:
                        orec["has_cot"] = True
                    if entry["is_scene_pioneer"]:
                        orec["pioneer_episodes"] += entry["pioneer_episodes"]
                        if bid not in orec["pioneer_scenes"]:
                            orec["pioneer_scenes"].append(bid)
                else:
                    orec["historical_superseded_datasets"] += 1

    contributors_list: list[dict[str, Any]] = []
    for norm_key, rec in contributor_board.items():
        name_key = str(rec.get("name") or "").strip().lower()
        reg_members = teams_by_key.get(name_key) or teams_by_key.get(norm_key) or []
        if reg_members:
            rec["team_members"] = _merge_team_members(reg_members, rec.get("team_members", []))
        rec["contribution_score"] = compute_aggregated_member_score(rec.pop("_active_entries", []))
        contributors_list.append(rec)
    contributors_list.sort(
        key=lambda c: (-c["contribution_score"], -c["episodes"], -c["datasets"], c["name"].lower()),
    )

    contrib_by_name = {str(c.get("name") or "").strip().lower(): c for c in contributors_list}
    organizations_list: list[dict[str, Any]] = []
    for orec in org_board.values():
        orec["contribution_score"] = compute_aggregated_member_score(orec.pop("_active_entries", []))
        member_keys = orec.pop("_member_keys", set())
        people: list[dict[str, str]] = []
        for m_name in orec.get("members", []):
            crec = contrib_by_name.get(m_name.strip().lower())
            if crec and crec.get("team_members"):
                people = _merge_team_members(people, crec["team_members"])
            elif crec:
                p_entry: dict[str, str] = {"name": crec["name"]}
                if crec.get("github"):
                    p_entry["github"] = crec["github"]
                if crec.get("hf"):
                    p_entry["hf"] = crec["hf"]
                people = _merge_team_members(people, [p_entry])
            else:
                people = _merge_team_members(people, [{"name": m_name}])
        orec["people"] = people
        orec["member_count"] = len(people) if people else len(member_keys)
        organizations_list.append(orec)
    organizations_list.sort(
        key=lambda o: (-o["contribution_score"], -o["episodes"], -o["datasets"], o["affiliation"].lower()),
    )

    community_datasets = [d for d in datasets if not d["is_example"]]
    active_community_datasets = [
        d for d in community_datasets if d["validation_status"] == "PASS" and not d["is_superseded"]
    ]
    covered_benchmarks = sum(1 for b in benchmarks_by_id.values() if b["contributed_datasets"] > 0)
    collected_count = sum(1 for d in active_community_datasets if d["in_sharerua_collection"])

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

    featured_showcase_url = _build_featured_showcase(reviews_dir, contracts_dir, datasets)

    catalog = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "featured_showcase_url": featured_showcase_url,
        "wave1_policy": wishlist.get("wave1_policy", {"wave_name": "Wave 1", "contributor_cap": 50, "max_episodes_per_layout": 10}),
        "ranking_policy": {
            "schema_version": RANKING_SCHEMA_VERSION,
            "doc_url": "https://github.com/rua-index/ShareRUA/blob/main/datakit/docs/credit-and-ranking.md",
            "scene_pioneer_episode_limit": SCENE_PIONEER_EPISODE_LIMIT,
            "scene_pioneer_bonus": SCENE_PIONEER_BONUS,
        },
        "ecosystem_links": wishlist.get("ecosystem_links", {}),
        "summary": {
            "total_benchmarks_tracked": len(benchmarks_by_id),
            "benchmarks_with_community_data": covered_benchmarks,
            "community_datasets": len(active_community_datasets),
            "collected_in_hf_sharerua": collected_count,
            "example_datasets": len(datasets) - len(community_datasets),
            "community_episodes": sum(d["episodes"] for d in active_community_datasets),
            "declared_external_episodes": sum(
                d["declared_total_episodes"]
                for d in active_community_datasets
                if d.get("declared_total_episodes", 0) > d["episodes"]
            ),
            "community_supervised_turns": sum(d["supervised_turns"] for d in active_community_datasets),
            "contributors_count": len(contributors_list),
            "organizations_count": len(organizations_list),
        },
        "dashboard": {
            "community": _aggregate_dashboard(community_datasets),
            "all": _aggregate_dashboard(datasets),
            "coverage": coverage,
        },
        "benchmarks": list(benchmarks_by_id.values()),
        "datasets": datasets,
        "contributors": contributors_list,
        "organizations": organizations_list,
        "reference_public_sources": wishlist.get("reference_public_sources", []),
    }

    if fetch_impact:
        from portal.scripts.hf_impact import collect_impact
        catalog["impact"] = collect_impact(datasets, repo_root / "workspace/.impact/history.json")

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
    parser.add_argument("--fetch-impact", action="store_true", help="Snapshot public HF downloads and likes")
    args = parser.parse_args(argv)
    catalog = build_site_catalog(args.repo_root, fetch_reviews=args.fetch_reviews, fetch_impact=args.fetch_impact)
    print(
        f"Built site catalog: {catalog['summary']['total_benchmarks_tracked']} benchmarks tracked, "
        f"{catalog['summary']['community_datasets']} community datasets, "
        f"{catalog['summary']['example_datasets']} reference examples."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
