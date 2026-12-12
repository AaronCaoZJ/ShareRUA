"""Package a validated dataset for Hugging Face upload and ShareRUA GitHub PR."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any
import zipfile

from sharerua.audit_pr import audit_contribution, format_audit_markdown
from sharerua.registry import registry_exists
from sharerua.review_builder import DEFAULT_MAX_REVIEW_TURNS, build_review_html
from sharerua.site_builder import build_site_catalog
from sharerua.validate import compute_action_dim, hf_preview_filename, resolve_dataset_dir, validate_dataset


def _format_action_space_detail(contract: dict[str, Any]) -> str:
    action_spec = contract.get("action_spec") if isinstance(contract.get("action_spec"), dict) else {}
    fields = action_spec.get("fields") if isinstance(action_spec.get("fields"), list) else []
    action_frame = action_spec.get("coordinate_frame", "base")
    action_dim = compute_action_dim(contract)
    non_numeric_hints = ("code", "string", "tool", "text", "command", "skill")
    is_symbolic = bool(fields) and all(
        any(h in str(f.get("unit", "")).lower() for h in non_numeric_hints)
        for f in fields
        if isinstance(f, dict)
    )
    if is_symbolic:
        return f"code/tool, frame `{action_frame}`"
    if action_dim > 0:
        return f"{action_dim} DoF, frame `{action_frame}`"
    return f"frame `{action_frame}`"


def render_hf_dataset_card(
    submission: dict[str, Any],
    contract: dict[str, Any],
    report: dict[str, Any],
    *,
    include_preview_section: bool = True,
) -> str:
    stats = report.get("stats", {})
    cameras = contract.get("cameras", [])
    state_fields = contract.get("state_spec", {}).get("fields", [])
    action_fields = contract.get("action_spec", {}).get("fields", [])
    action_dim = compute_action_dim(contract)
    dmeta = submission.get("dataset_meta") if isinstance(submission.get("dataset_meta"), dict) else {}
    training_eligible = bool(submission.get("training_eligible", True))
    dataset_split = str(
        submission.get("dataset_split")
        or ("example" if submission.get("is_example") else ("train" if training_eligible else "eval"))
    )
    preview_name = hf_preview_filename(submission["hf_dataset_id"])
    license_raw = str(submission.get("license", "mit"))
    license_id = license_raw.lower()
    contributors = ", ".join(c.get("name", "") for c in submission.get("contributors", []) if c.get("name"))

    cam_rows = "\n".join(
        f"| `{c.get('id')}` | {c.get('role', '-')} | {c.get('resolution', '-')} |" for c in cameras
    ) or "| - | - | - |"
    state_rows = "\n".join(
        f"| `{f.get('name')}` | `{f.get('shape', '-')}` | `{f.get('unit')}` | {f.get('description')} |"
        for f in state_fields
    ) or "| - | - | - | - |"
    action_rows = "\n".join(
        f"| `{f.get('name')}` | `{f.get('shape', '-')}` | `{f.get('unit')}` | {f.get('description')} |"
        for f in action_fields
    ) or "| - | - | - | - |"

    extra_lines: list[str] = []
    if dmeta.get("data_origin"):
        extra_lines.append(f"- **Data Origin**: `{dmeta['data_origin']}`")
    if dmeta.get("rollout_method"):
        extra_lines.append(f"- **Rollout / Collection Method**: `{dmeta['rollout_method']}`")
    if dmeta.get("cot_pattern"):
        extra_lines.append(f"- **CoT Pattern**: `{dmeta['cot_pattern']}` (`cot_source: {submission.get('cot_source')}`)")
    if dmeta.get("outcome_tier"):
        extra_lines.append(f"- **Outcome Tier**: `{dmeta['outcome_tier']}`")
    extra_block = "\n".join(extra_lines)
    if extra_block:
        extra_block += "\n"

    provenance_lines: list[str] = []
    src_url = submission.get("source_dataset_url") or dmeta.get("source_dataset_url")
    src_name = dmeta.get("source_dataset_name") or dmeta.get("harness")
    if src_name:
        provenance_lines.append(f"- **Upstream Source / Project**: {src_name}")
    if src_url:
        provenance_lines.append(f"- **Original Dataset URL**: {src_url}")
    if submission.get("paper_url"):
        provenance_lines.append(f"- **Paper**: {submission['paper_url']}")
    if submission.get("code_url"):
        provenance_lines.append(f"- **Code / Harness Repo**: {submission['code_url']}")
    if dmeta.get("data_origin"):
        provenance_lines.append(
            f"- **Data Origin Type**: `{dmeta['data_origin']}` (`contribution_type: {submission.get('contribution_type', 'new_dataset')}`)"
        )
    if dmeta.get("environment"):
        provenance_lines.append(f"- **Environment / Simulator**: {dmeta['environment']}")
    if dmeta.get("policy_or_agent"):
        provenance_lines.append(f"- **Policy / Data Collection Agent**: {dmeta['policy_or_agent']}")
    if dmeta.get("success_filter"):
        provenance_lines.append(f"- **Selection & Filtering**: `success_filter={dmeta['success_filter']}`")
    if dmeta.get("task_families"):
        fams = ", ".join(f"`{x}`" for x in dmeta["task_families"])
        provenance_lines.append(f"- **Task Families / Suites**: {fams}")
    if dmeta.get("collection_period"):
        provenance_lines.append(f"- **Collection Period**: `{dmeta['collection_period']}`")
    provenance_lines.append(f"- **License**: `{license_raw}` (original upstream license and attribution preserved)")
    if dmeta.get("source_attribution"):
        provenance_lines.append(f"- **Attribution**: {dmeta['source_attribution']}")
    if dmeta.get("notes"):
        provenance_lines.append(f"- **Conversion & Provenance Notes**: {dmeta['notes']}")
    provenance_block = "\n".join(provenance_lines)

    action_detail = _format_action_space_detail(contract)
    action_summary = f"`{contract.get('action_spec', {}).get('control_mode', 'custom')}` ({action_detail})"

    preview_section = ""
    if include_preview_section and preview_name:
        preview_section = (
            "\n## Visual Trajectory Inspection\n\n"
            f"Download **`{preview_name}`** and open it in a browser to inspect synchronized multi-camera "
            "observations, physical states, `<think>` rationales, and supervised actions turn-by-turn.\n"
        )

    return f"""---
license: {license_id}
task_categories:
  - robotics
tags:
  - shareRUA
  - robot-use-agent
  - rua-trajectories
  - embodied-agent
  - robot-trajectories
---

# {submission.get("title", submission.get("slug", "ShareRUA Dataset"))}

{submission.get("summary", "Multi-turn Robot-Use Agent (RUA) trajectory dataset standardized with ShareRUA.")}

Part of the **[ShareRUA Open Robot Interaction Data Hub](https://github.com/shareRUA/shareRUA)** (collected under **[Hugging Face `shareRUA`](https://huggingface.co/shareRUA)**).

- **Benchmark / Scene**: `{submission.get("benchmark_id")}`
- **Dataset Split**: `{dataset_split}` (`training_eligible: {training_eligible}`)
- **Contribution Type**: `{submission.get("contribution_type", "new_dataset")}`
- **Source Track**: `{submission.get("source_track")}`
{extra_block}- **Embodiment & Action Space**: `{contract.get("embodiment")}` / {action_summary}
- **Contributors**: {contributors}
- **ShareRUA Validation**: `{report.get("status")}` (`episodes={stats.get("episodes", 0)}`, `supervised_turns={stats.get("supervised_turns", 0)}`, `unique_layouts={stats.get("unique_layouts", 0)}`, `max_per_layout={stats.get("max_episodes_per_layout", 0)}`)
- **Train / Eval Split Hygiene**: `holdout_verified={submission.get("holdout_verified")}` ({submission.get("holdout_statement", "Verified clean train/eval split separation.")})

## Data Source & Provenance

{provenance_block}
{preview_section}
## Physical Observation & Action Contract (`contract.json`)

### Cameras (Order in `user` Turns)

| Camera ID | Role | Resolution |
| --- | --- | --- |
{cam_rows}

### State Specification (`{contract.get("state_spec", {}).get("coordinate_frame", "base")}`)

| Field | Shape | Unit | Description |
| --- | --- | --- | --- |
{state_rows}

### Action Specification (`{contract.get("action_spec", {}).get("control_mode", "action")}`, {action_detail})

| Field | Shape | Unit | Description |
| --- | --- | --- | --- |
{action_rows}

## Loading `rollouts.jsonl`

`rollouts.jsonl` uses a standard multi-turn multimodal chat JSONL format (`uid`, `messages` with `system`/`user`/`assistant`, optional zero-based `supervise`, and `meta`) compatible with standard VLM SFT / RL frameworks (for example, [StarRUA](https://github.com/starVLA/starVLA/tree/main/starRUA)):

```python
import json
from pathlib import Path

with Path("rollouts.jsonl").open("r", encoding="utf-8") as f:
    first_episode = json.loads(f.readline())
print(first_episode["uid"], len(first_episode["messages"]), first_episode.get("meta"))
```
"""


def render_pr_description(
    submission: dict[str, Any],
    contract: dict[str, Any],
    report: dict[str, Any],
    audit: dict[str, Any] | None = None,
) -> str:
    slug = submission.get("slug", "dataset")
    hf_id = submission["hf_dataset_id"]
    preview_name = hf_preview_filename(hf_id)
    attachment_name = Path(preview_name).with_suffix(".zip").name
    stats = report.get("stats", {})
    hashes = report.get("hashes", {})
    dmeta = submission.get("dataset_meta") if isinstance(submission.get("dataset_meta"), dict) else {}
    action_mode = contract.get("action_spec", {}).get("control_mode", "custom")
    action_detail = _format_action_space_detail(contract)
    training_eligible = bool(submission.get("training_eligible", True))
    dataset_split = str(submission.get("dataset_split") or ("train" if training_eligible else "eval"))
    contributors = ", ".join(
        f"{c.get('name', '')}" + (f" (@{c['github']})" if c.get("github") else "")
        for c in submission.get("contributors", [])
        if c.get("name")
    )

    lines = [
        f"## ShareRUA Dataset Contribution: `{slug}`",
        "",
        f"- **Title**: {submission.get('title', slug)}",
        f"- **Benchmark**: `{submission.get('benchmark_id')}`",
        f"- **Hugging Face Dataset**: https://huggingface.co/datasets/{hf_id}",
        f"- **Contributors (Wall & Technical Report Co-Authorship)**: {contributors}",
        f"- **Dataset Split**: `{dataset_split}` (`training_eligible={training_eligible}`)",
        f"- **Method & CoT Lane**: `data_origin={dmeta.get('data_origin', '-')}`, `rollout_method={dmeta.get('rollout_method', '-')}`, `cot_pattern={dmeta.get('cot_pattern', '-')}`",
    ]
    if dmeta.get("outcome_tier"):
        lines.append(f"- **Outcome Tier**: `{dmeta['outcome_tier']}`")
    lines.extend(
        [
            f"- **Declared Action Space**: `{action_mode}` ({action_detail})",
            f"- **Validated Stats**: `{stats.get('episodes', 0)}` episodes, `{stats.get('supervised_turns', 0)}` supervised turns, `{stats.get('unique_layouts', 0)}` unique layouts (`max={stats.get('max_episodes_per_layout', 0)}/layout`)",
            f"- **`rollouts.jsonl` SHA256**: `{hashes.get('rollouts_jsonl_sha256')}`",
            "",
            "### Contributor Checklist",
            f"- [ ] Uploaded full dataset (`rollouts.jsonl`, `frames/`, `{preview_name}`, `README.md`, `contract.json`, `submission.json`) to my public Hugging Face repository above.",
            f"- [ ] Dragged & dropped `{attachment_name}` into this PR description or comment (NOT committed to Git).",
            f"- [ ] Committed ONLY lightweight files under `contributions/{slug}/` (<= 1 MiB, zero `.html` / `.zip`, no edits to `site/data/`).",
            "- [ ] Confirmed `train` vs `eval` split isolation and (for real robots) strict `success_complete` vs `goal_directed_partial` separation.",
            "- [ ] Verified contributor names and affiliations in `submission.json` for the Contributors Wall and ShareRUA Technical Report.",
            "",
            "### Interactive Review Attachment",
            f"<!-- Drag and drop workspace/{slug}/pr_attachments/{attachment_name} right below this line -->",
            "",
        ]
    )
    if audit is not None:
        lines.append("### Local Preflight Audit (`sharerua audit-pr`)")
        lines.append("")
        lines.append(format_audit_markdown(audit).strip())
        lines.append("")
    return "\n".join(lines)


def pr_attachments_dir(dataset_dir: Path, slug: str) -> Path:
    """Return workspace/<slug>/pr_attachments (sibling of hf_dataset/) so the HF upload folder stays pure."""
    hf_dir = resolve_dataset_dir(dataset_dir)
    if hf_dir.name == "hf_dataset":
        return hf_dir.parent / "pr_attachments"
    return hf_dir.parent / f"{slug}_pr_attachments"


def pack_submission(
    dataset_dir: Path,
    repo_root: Path,
    max_review_episodes: int = 5,
    max_review_turns: int = DEFAULT_MAX_REVIEW_TURNS,
    review_seed: int | None = None,
    rebuild_site: bool = False,
) -> Path:
    dataset_dir = resolve_dataset_dir(dataset_dir)
    repo_root = repo_root.resolve()

    report = validate_dataset(dataset_dir, write_report=True)
    if report["status"] != "PASS":
        raise ValueError(
            f"Dataset validation FAILED with {report['error_count']} error(s); fix errors before packing."
        )

    submission_path = dataset_dir / "submission.json"
    if not submission_path.exists():
        raise FileNotFoundError(
            f"Missing {submission_path}. Create submission.json (see docs/submission.md) before packing."
        )

    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    contract = json.loads((dataset_dir / "contract.json").read_text(encoding="utf-8"))
    slug = submission["slug"]

    review_path = build_review_html(
        dataset_dir,
        max_episodes=max_review_episodes,
        max_turns=max_review_turns,
        seed=review_seed,
    )

    # Keep PR helper files outside dataset_dir so dataset_dir can be uploaded directly to Hugging Face
    pr_dir = pr_attachments_dir(dataset_dir, slug)
    pr_dir.mkdir(parents=True, exist_ok=True)
    review_zip_path = pr_dir / review_path.with_suffix(".zip").name
    with zipfile.ZipFile(review_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(review_path, arcname=review_path.name)

    # Clean up files produced by earlier versions when repacking.
    for old_path in (
        dataset_dir / "review.html",
        dataset_dir / "review.html.zip",
        dataset_dir / "PR_DESCRIPTION.md",
        pr_dir / "review.html.zip",
    ):
        if old_path.exists() and not old_path.samefile(review_path):
            old_path.unlink()

    hf_card = render_hf_dataset_card(submission, contract, report)
    (dataset_dir / "README.md").write_text(hf_card, encoding="utf-8")

    contrib_dir = repo_root / "contributions" / slug
    contrib_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("submission.json", "contract.json", "validation_report.json"):
        shutil.copy2(dataset_dir / fname, contrib_dir / fname)

    stale_review = contrib_dir / "review.html"
    if stale_review.exists():
        stale_review.unlink()

    if (dataset_dir / "converter.py").exists():
        shutil.copy2(dataset_dir / "converter.py", contrib_dir / "converter.py")

    preflight_audit = audit_contribution(
        contrib_dir,
        repo_root=repo_root,
        verify_hf=False,
        review_html_path=review_path,
    )
    pr_md = render_pr_description(submission, contract, report, audit=preflight_audit)
    (pr_dir / "PR_DESCRIPTION.md").write_text(pr_md, encoding="utf-8")

    if rebuild_site and registry_exists(repo_root) and (repo_root / "site").is_dir():
        build_site_catalog(repo_root)

    return contrib_dir
