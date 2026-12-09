"""Maintainer & CI audit tool for incoming ShareRUA Pull Requests."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.request

from sharerua.validate import LEAKAGE_PATTERNS, validate_contract, validate_submission

PAYLOAD_RE = re.compile(r"const\s+PAYLOAD\s*=\s*(\{.*?\});\s*\n\s*const\s+\$", re.DOTALL)
MAX_CONTRIB_DIR_BYTES = 15 * 1024 * 1024  # 15 MB guardrail for Git repo health


def verify_hf_remote(
    hf_dataset_id: str,
    expected_rollouts_sha256: str | None,
    errors: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    """Verify public accessibility and LFS SHA256 of rollouts.jsonl on Hugging Face Hub."""
    result: dict[str, Any] = {
        "checked": True,
        "hf_dataset_id": hf_dataset_id,
        "reachable": False,
        "is_public": False,
        "rollouts_jsonl_found": False,
        "rollouts_sha256_match": None,
    }
    meta_url = f"https://huggingface.co/api/datasets/{hf_dataset_id}"
    tree_url = f"https://huggingface.co/api/datasets/{hf_dataset_id}/tree/main"

    try:
        req = urllib.request.Request(meta_url, headers={"User-Agent": "sharerua-audit/0.1"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        result["reachable"] = True
        result["is_public"] = not bool(meta.get("private", False))
        if not result["is_public"]:
            errors.append(f"HF repo '{hf_dataset_id}' is marked private; must be open-source public")
    except urllib.error.HTTPError as exc:
        errors.append(f"HF dataset '{hf_dataset_id}' HTTP {exc.code}: ensure it is uploaded and public")
        return result
    except Exception as exc:
        warnings.append(f"Could not reach Hugging Face API ({exc}); rerun with network access")
        return result

    try:
        req_tree = urllib.request.Request(tree_url, headers={"User-Agent": "sharerua-audit/0.1"})
        with urllib.request.urlopen(req_tree, timeout=15) as resp:
            tree = json.loads(resp.read().decode("utf-8"))
        files_by_path = {item.get("path"): item for item in tree if isinstance(item, dict)}
        if "rollouts.jsonl" not in files_by_path:
            errors.append(f"HF repo '{hf_dataset_id}' does not contain root 'rollouts.jsonl'")
        else:
            result["rollouts_jsonl_found"] = True
            item = files_by_path["rollouts.jsonl"]
            remote_sha = (item.get("lfs") or {}).get("oid")
            if remote_sha and expected_rollouts_sha256:
                matches = remote_sha == expected_rollouts_sha256
                result["rollouts_sha256_match"] = matches
                result["remote_rollouts_lfs_sha256"] = remote_sha
                if not matches:
                    errors.append(
                        f"HF rollouts.jsonl LFS SHA256 ({remote_sha[:12]}...) does not match "
                        f"validation_report.json ({expected_rollouts_sha256[:12]}...)"
                    )
            elif not remote_sha:
                warnings.append(
                    "HF rollouts.jsonl is stored as regular Git blob (non-LFS); LFS OID comparison skipped"
                )
        if "contract.json" not in files_by_path:
            warnings.append(f"HF repo '{hf_dataset_id}' is missing contract.json (recommended alongside rollouts.jsonl)")
    except Exception as exc:
        warnings.append(f"Could not inspect HF file tree for '{hf_dataset_id}': {exc}")

    return result


def audit_contribution(
    contrib_dir: Path,
    repo_root: Path,
    verify_hf: bool = False,
) -> dict[str, Any]:
    """Audit a contributions/<slug>/ directory for PR review."""
    contrib_dir = contrib_dir.resolve()
    repo_root = repo_root.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    required = ("submission.json", "contract.json", "validation_report.json", "review.html")
    for fname in required:
        if not (contrib_dir / fname).exists():
            errors.append(f"Missing required PR artifact: {fname}")

    total_bytes = sum(f.stat().st_size for f in contrib_dir.rglob("*") if f.is_file())
    if total_bytes > MAX_CONTRIB_DIR_BYTES:
        errors.append(
            f"Contribution directory size ({total_bytes / (1024*1024):.2f} MiB) exceeds 15 MiB Git limit; "
            "keep raw frames/videos on Hugging Face only"
        )

    forbidden_exts = {".mp4", ".tar", ".gz", ".zip", ".parquet", ".hdf5", ".h5", ".pt", ".safetensors"}
    for f in contrib_dir.rglob("*"):
        if f.is_file() and f.suffix.lower() in forbidden_exts:
            errors.append(f"Forbidden binary media file in Git PR directory: {f.name}")

    submission: dict[str, Any] = {}
    contract: dict[str, Any] = {}
    report: dict[str, Any] = {}

    if (contrib_dir / "submission.json").exists():
        try:
            submission = json.loads((contrib_dir / "submission.json").read_text(encoding="utf-8"))
            validate_submission(submission, errors, warnings)
            if submission.get("slug") != contrib_dir.name:
                errors.append(
                    f"Directory name '{contrib_dir.name}' must match submission.json slug '{submission.get('slug')}'"
                )
            hf_id = str(submission.get("hf_dataset_id", ""))
            if "/" not in hf_id or hf_id.startswith("/") or hf_id.endswith("/"):
                errors.append(
                    f"submission.json: hf_dataset_id '{hf_id}' must be '<org-or-user>/<dataset-repo>'"
                )
        except json.JSONDecodeError as exc:
            errors.append(f"submission.json: invalid JSON ({exc})")

    declared_cameras: list[str] = []
    if (contrib_dir / "contract.json").exists():
        try:
            contract = json.loads((contrib_dir / "contract.json").read_text(encoding="utf-8"))
            declared_cameras = validate_contract(contract, errors, warnings)
        except json.JSONDecodeError as exc:
            errors.append(f"contract.json: invalid JSON ({exc})")

    if (contrib_dir / "validation_report.json").exists():
        try:
            report = json.loads((contrib_dir / "validation_report.json").read_text(encoding="utf-8"))
            if report.get("status") != "PASS":
                errors.append(f"validation_report.json status is {report.get('status')!r}, expected 'PASS'")
            if int(report.get("stats", {}).get("episodes", 0)) <= 0:
                errors.append("validation_report.json reports 0 episodes")
        except json.JSONDecodeError as exc:
            errors.append(f"validation_report.json: invalid JSON ({exc})")

    # Cross-check against registry/wishlist.json
    wishlist_path = repo_root / "registry" / "wishlist.json"
    known_benchmarks: set[str] = set()
    if wishlist_path.exists():
        wishlist = json.loads(wishlist_path.read_text(encoding="utf-8"))
        known_benchmarks = {b["id"] for b in wishlist.get("benchmarks", [])}
        bid = str(submission.get("benchmark_id", ""))
        if bid and bid not in known_benchmarks and not bid.startswith("custom_"):
            warnings.append(
                f"benchmark_id '{bid}' is not in registry/wishlist.json (use a registered ID or 'custom_<name>')"
            )

    # Inspect embedded review.html payload for consistency and visual samples
    review_summary: dict[str, Any] = {}
    if (contrib_dir / "review.html").exists():
        html = (contrib_dir / "review.html").read_text(encoding="utf-8", errors="replace")
        m = PAYLOAD_RE.search(html)
        if not m:
            errors.append("review.html: could not locate valid ShareRUA PAYLOAD JSON block")
        else:
            try:
                payload = json.loads(m.group(1).replace("<\\/", "</"))
                p_meta = payload.get("meta", {})
                p_eps = payload.get("episodes", [])
                review_summary = {
                    "embedded_episodes": len(p_eps),
                    "embedded_turns": sum(len(ep.get("turns", [])) for ep in p_eps),
                    "cameras": p_meta.get("cameras", []),
                }
                if not p_eps:
                    errors.append("review.html: contains 0 embedded preview episodes")
                if p_meta.get("cameras") != declared_cameras and declared_cameras:
                    warnings.append(
                        f"review.html cameras {p_meta.get('cameras')} differ from contract.json {declared_cameras}"
                    )
                for ep in p_eps:
                    for t in ep.get("turns", []):
                        utext = str(t.get("user_text", ""))
                        for pat in LEAKAGE_PATTERNS:
                            if pat.search(utext):
                                errors.append(
                                    f"review.html ({ep.get('uid')}): potential leakage ({pat.pattern}) in displayed user_text"
                                )
                        imgs = t.get("images", [])
                        if any(not str(im.get("data", "")).startswith("data:image/") for im in imgs):
                            errors.append(f"review.html ({ep.get('uid')}): broken or non-embedded preview image URI")
            except Exception as exc:
                errors.append(f"review.html: failed to parse embedded PAYLOAD ({exc})")

    hf_check: dict[str, Any] = {"checked": False}
    if verify_hf and submission.get("hf_dataset_id") and not submission.get("is_example", False):
        expected_sha = (report.get("hashes") or {}).get("rollouts_jsonl_sha256")
        hf_check = verify_hf_remote(str(submission["hf_dataset_id"]), expected_sha, errors, warnings)

    status = "PASS" if not errors else "FAIL"
    return {
        "status": status,
        "slug": contrib_dir.name,
        "title": submission.get("title", contrib_dir.name),
        "benchmark_id": submission.get("benchmark_id"),
        "contribution_type": submission.get("contribution_type", "new_dataset"),
        "source_track": submission.get("source_track"),
        "hf_dataset_id": submission.get("hf_dataset_id"),
        "size_mib": round(total_bytes / (1024 * 1024), 3),
        "reported_episodes": report.get("stats", {}).get("episodes", 0),
        "reported_supervised_turns": report.get("stats", {}).get("supervised_turns", 0),
        "review_html": review_summary,
        "hf_remote_verification": hf_check,
        "errors": errors,
        "warnings": warnings,
    }


def format_audit_markdown(audit: dict[str, Any]) -> str:
    icon = "✅" if audit["status"] == "PASS" else "❌"
    hf_id = audit.get("hf_dataset_id") or "-"
    lines = [
        f"### {icon} ShareRUA PR Audit: `{audit['slug']}` — **{audit['status']}**",
        "",
        f"- **Title**: {audit.get('title')}",
        f"- **Benchmark**: `{audit.get('benchmark_id')}` · **Track**: `{audit.get('source_track')}` · **Type**: `{audit.get('contribution_type')}`",
        f"- **Contributor HF Repo**: [`{hf_id}`](https://huggingface.co/datasets/{hf_id})",
        f"- **Reported Volume**: `{audit.get('reported_episodes')}` episodes · `{audit.get('reported_supervised_turns')}` supervised turns",
        f"- **Embedded `review.html`**: `{audit.get('review_html', {}).get('embedded_episodes', 0)}` sampled episodes (`{audit.get('size_mib')} MiB` total PR footprint)",
    ]
    hf = audit.get("hf_remote_verification", {})
    if hf.get("checked"):
        sha_note = (
            "LFS SHA256 verified ✓"
            if hf.get("rollouts_sha256_match") is True
            else ("LFS SHA256 MISMATCH ✕" if hf.get("rollouts_sha256_match") is False else "blob checked")
        )
        lines.append(
            f"- **HF Remote Check**: reachable=`{hf.get('reachable')}`, public=`{hf.get('is_public')}`, "
            f"rollouts.jsonl=`{hf.get('rollouts_jsonl_found')}` ({sha_note})"
        )
    if audit["errors"]:
        lines.append("\n#### Blocking Errors")
        lines.extend(f"- ❌ {e}" for e in audit["errors"])
    if audit["warnings"]:
        lines.append("\n#### Warnings / Reviewer Notes")
        lines.extend(f"- ⚠️ {w}" for w in audit["warnings"])
    if audit["status"] == "PASS":
        lines.append(
            "\n#### Maintainer Post-Merge Action\n"
            f"- [ ] Visually spot-check `contributions/{audit['slug']}/review.html`\n"
            f"- [ ] Add `https://huggingface.co/datasets/{hf_id}` to the official **[Hugging Face `shareRUA` Collection](https://huggingface.co/shareRUA)**"
        )
    return "\n".join(lines) + "\n"
