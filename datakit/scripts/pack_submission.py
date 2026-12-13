"""Package a validated dataset for Hugging Face upload and ShareRUA GitHub PR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from portal.scripts.audit_pr import audit_contribution, format_audit_markdown
from portal.scripts.build_site import build_site_catalog
from portal.scripts.registry import registry_exists
from datakit.scripts.build_review import DEFAULT_MAX_REVIEW_TURNS, build_review_html
from datakit.scripts.parquet_io import DEFAULT_SHARD_MB, pack_dataset_to_parquet, pyarrow_available
from datakit.scripts.validate import compute_action_dim, hf_preview_filename, resolve_dataset_dir, validate_dataset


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

    storage_format = str(report.get("storage_format") or "jsonl_frames")
    parquet_shards = report.get("parquet_shards") if isinstance(report.get("parquet_shards"), list) else []
    if storage_format == "parquet" and parquet_shards:
        total_mb = sum(int(s.get("size_bytes", 0)) for s in parquet_shards) / (1024 * 1024)
        splits_present = sorted({str(s.get("split", "train")) for s in parquet_shards})
        default_split = "train" if "train" in splits_present else splits_present[0]
        hf_id_card = submission.get("hf_dataset_id", "<your-hf-org>/<dataset-name>")
        loading_section = f"""## Loading Parquet Shards (`data/*.parquet`)

This dataset is packaged as Hugging Face native Parquet shards (`{len(parquet_shards)}` shard(s), `{total_mb:.2f} MiB`, splits: `{", ".join(splits_present)}`) with embedded `Sequence(Image)` bytes and typed multi-turn `messages` (`uid`, `messages`, `images`, `supervise`, `split`, `benchmark`, `suite_or_task`, `layout_id`, `success`, `outcome_tier`, `meta_json`).

```python
from datasets import load_dataset

ds = load_dataset("{hf_id_card}", split="{default_split}", streaming=True)
ep = next(iter(ds))
print(ep["uid"], len(ep["messages"]), len(ep["images"]))

# Resolve image blocks inside each turn directly to PIL Images:
for msg in ep["messages"]:
    for blk in msg["content"]:
        if blk["type"] == "image":
            pil_img = ep["images"][blk["image_index"]]
```

Need local `rollouts.jsonl` + `frames/` for an existing JSONL loader (such as [StarRUA](https://github.com/starVLA/starVLA/tree/main/starRUA))? Unpack losslessly in one command:

```bash
python3 datakit/scripts/unpack_parquet.py /path/to/downloaded_repo --out /path/to/unpacked
```"""
    elif storage_format == "custom_adapter":
        loading_section = f"""## Loading via ShareRUA Adapter (`converter.py`)

This dataset keeps its original custom layout on Hugging Face (zero re-upload) and is indexed in ShareRUA with a verified physical contract (`contract.json`), sample visual preview (`{preview_name}`), and a reproducible converter/adapter script (`contributions/{submission.get('slug', 'dataset')}/converter.py` in `rua-index/ShareRUA`)."""
    else:
        loading_section = """## Loading `rollouts.jsonl`

`rollouts.jsonl` uses a standard multi-turn multimodal chat JSONL format (`uid`, `messages` with `system`/`user`/`assistant`, optional zero-based `supervise`, and `meta`) compatible with standard VLM SFT / RL frameworks (for example, [StarRUA](https://github.com/starVLA/starVLA/tree/main/starRUA)):

```python
import json
from pathlib import Path

with Path("rollouts.jsonl").open("r", encoding="utf-8") as f:
    first_episode = json.loads(f.readline())
print(first_episode["uid"], len(first_episode["messages"]), first_episode.get("meta"))
```"""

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

Part of the **[ShareRUA Open Robot-Use Data Hub](https://github.com/rua-index/ShareRUA)** (collected under **[Hugging Face `shareRUA`](https://huggingface.co/shareRUA)**).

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

{loading_section}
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
    storage_format = str(report.get("storage_format") or "jsonl_frames")
    parquet_shards = report.get("parquet_shards") if isinstance(report.get("parquet_shards"), list) else []
    if storage_format == "parquet" and parquet_shards:
        total_mib = sum(int(s.get("size_bytes", 0)) for s in parquet_shards) / (1024 * 1024)
        hash_line = f"- **HF Format Tier**: `Parquet Standard` (`{len(parquet_shards)}` shard(s), `{total_mib:.2f} MiB`; source `rollouts.jsonl` SHA256: `{hashes.get('rollouts_jsonl_sha256')}`)"
        upload_item = f"- [ ] Uploaded full Parquet dataset (`data/*.parquet`, `{preview_name}`, `README.md`, `contract.json`, `submission.json`, `validation_report.json`; no loose `frames/`) to my public Hugging Face repository above."
    elif storage_format == "custom_adapter":
        hash_line = f"- **HF Format Tier**: `Custom + Adapter` (`sample_verified`, zero re-upload; reproducible adapter: `contributions/{slug}/converter.py`; sample `rollouts.jsonl` SHA256: `{hashes.get('rollouts_jsonl_sha256')}`)"
        upload_item = f"- [ ] Confirmed existing Hugging Face repository above is public and included reproducible `converter.py` in `contributions/{slug}/` (zero re-upload required; optionally uploaded `contract.json` and `{preview_name}` to HF)."
    else:
        hash_line = f"- **HF Format Tier**: `JSONL Compatible` (`rollouts.jsonl` SHA256: `{hashes.get('rollouts_jsonl_sha256')}`)"
        upload_item = f"- [ ] Uploaded full dataset (`rollouts.jsonl`, `frames/`, `{preview_name}`, `README.md`, `contract.json`, `submission.json`) to my public Hugging Face repository above."

    lines.extend(
        [
            f"- **Declared Action Space**: `{action_mode}` ({action_detail})",
            f"- **Validated Stats**: `{stats.get('episodes', 0)}` episodes, `{stats.get('supervised_turns', 0)}` supervised turns, `{stats.get('unique_layouts', 0)}` unique layouts (`max={stats.get('max_episodes_per_layout', 0)}/layout`)",
            hash_line,
            "",
            "### Contributor Checklist",
            upload_item,
            f"- [ ] Dragged & dropped `{attachment_name}` into this PR description or comment (NOT committed to Git).",
            f"- [ ] Committed ONLY lightweight files under `contributions/{slug}/` (<= 1 MiB, zero `.html` / `.zip`, no edits to `portal/site/data/`).",
            "- [ ] Confirmed `train` vs `eval` split isolation and (for real robots) strict `success_complete` vs `goal_directed_partial` separation.",
            "- [ ] Verified contributor names and affiliations in `submission.json` for the Contributors Wall and ShareRUA Technical Report.",
            "",
            "### Interactive Review Attachment",
            f"<!-- Drag and drop workspace/{slug}/pr_attachments/{attachment_name} right below this line -->",
            "",
        ]
    )
    if audit is not None:
        lines.append("### Local Preflight Audit (`portal/scripts/audit_pr.py`)")
        lines.append("")
        lines.append(format_audit_markdown(audit).strip())
        lines.append("")
    return "\n".join(lines)


def pr_attachments_dir(dataset_dir: Path, slug: str) -> Path:
    """Return workspace/<slug>/pr_attachments (sibling of staging/ and hf_dataset/)."""
    src_dir = resolve_dataset_dir(dataset_dir)
    if src_dir.name in {"staging", "hf_dataset", "hf_parquet"}:
        return src_dir.parent / "pr_attachments"
    return src_dir.parent / f"{slug}_pr_attachments"


def resolve_hf_output_dir(
    source_dir: Path,
    slug: str,
    storage_format: str,
    explicit_out_dir: Path | None = None,
) -> Path:
    """Return the pure Hugging Face upload directory for the selected storage format."""
    if explicit_out_dir is not None:
        return explicit_out_dir.resolve()
    if storage_format == "parquet":
        if source_dir.name == "staging":
            return source_dir.parent / "hf_dataset"
        if source_dir.name == "hf_dataset":
            return source_dir.parent / "hf_parquet"
        return source_dir.parent / f"{slug}_hf_dataset"
    return source_dir


def pack_submission(
    dataset_dir: Path,
    repo_root: Path,
    max_review_episodes: int = 5,
    max_review_turns: int = DEFAULT_MAX_REVIEW_TURNS,
    review_seed: int | None = None,
    rebuild_site: bool = False,
    output_format: str = "auto",
    shard_mb: int = DEFAULT_SHARD_MB,
    hf_out_dir: Path | None = None,
) -> Path:
    source_dir = resolve_dataset_dir(dataset_dir)
    repo_root = repo_root.resolve()

    if output_format not in {"auto", "parquet", "legacy_jsonl", "custom_adapter"}:
        raise ValueError(
            f"Unsupported output_format: {output_format!r} (expected auto, parquet, legacy_jsonl, or custom_adapter)"
        )

    is_custom_adapter = output_format == "custom_adapter"
    use_parquet = (not is_custom_adapter) and (
        (output_format == "parquet") or (output_format == "auto" and pyarrow_available())
    )
    if output_format == "parquet" and not pyarrow_available():
        raise ImportError(
            "pyarrow is required for --format parquet. Install it with: pip install pyarrow "
            "(or pass --format legacy_jsonl for tiny local examples, or --format custom_adapter for zero-reupload indexing)."
        )

    converter_src = next(
        (p for p in (source_dir / "converter.py", source_dir.parent / "converter.py") if p.exists()),
        None,
    )
    if is_custom_adapter and converter_src is None:
        raise FileNotFoundError(
            f"--format custom_adapter requires a reproducible converter/adapter script at {source_dir / 'converter.py'} "
            "so downstream users can load or convert your existing Hugging Face dataset."
        )

    report = validate_dataset(source_dir, write_report=True)
    if report["status"] != "PASS":
        raise ValueError(
            f"Dataset validation FAILED with {report['error_count']} error(s); fix errors before packing."
        )

    submission_path = source_dir / "submission.json"
    if not submission_path.exists():
        raise FileNotFoundError(
            f"Missing {submission_path}. Create submission.json (see datakit/docs/submission.md) before packing."
        )

    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    contract = json.loads((source_dir / "contract.json").read_text(encoding="utf-8"))
    slug = submission["slug"]
    hf_id = str(submission.get("hf_dataset_id", ""))
    preview_name = hf_preview_filename(hf_id) or f"{slug}.html"

    target_format = "custom_adapter" if is_custom_adapter else ("parquet" if use_parquet else "jsonl_frames")
    hf_dir = resolve_hf_output_dir(source_dir, slug, target_format, explicit_out_dir=hf_out_dir)
    hf_dir.mkdir(parents=True, exist_ok=True)

    if use_parquet:
        parquet_shards = pack_dataset_to_parquet(
            source_dir,
            hf_dir,
            shard_mb=shard_mb,
            submission=submission,
        )
        report["storage_format"] = "parquet"
        report["validation_scope"] = "full"
        report["parquet_shards"] = parquet_shards
        stale_jsonl = hf_dir / "rollouts.jsonl"
        if stale_jsonl.exists() and not stale_jsonl.samefile(source_dir / "rollouts.jsonl"):
            stale_jsonl.unlink()
        stale_frames = hf_dir / "frames"
        if stale_frames.is_dir() and stale_frames.resolve() != (source_dir / "frames").resolve():
            shutil.rmtree(stale_frames)
        for fname in ("submission.json", "contract.json"):
            src_f = source_dir / fname
            dst_f = hf_dir / fname
            if src_f.resolve() != dst_f.resolve():
                shutil.copy2(src_f, dst_f)
        if converter_src is not None:
            dst_c = hf_dir / "converter.py"
            if converter_src.resolve() != dst_c.resolve():
                shutil.copy2(converter_src, dst_c)
        (hf_dir / "validation_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    elif is_custom_adapter:
        report["storage_format"] = "custom_adapter"
        report["validation_scope"] = "sample_verified"
        report["adapter_script"] = "converter.py"
        if converter_src is not None and converter_src.resolve() != (hf_dir / "converter.py").resolve():
            shutil.copy2(converter_src, hf_dir / "converter.py")
        (hf_dir / "validation_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    else:
        report["storage_format"] = "jsonl_frames"
        report["validation_scope"] = "full"
        (hf_dir / "validation_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    review_path = build_review_html(
        source_dir,
        output_path=hf_dir / preview_name,
        max_episodes=max_review_episodes,
        max_turns=max_review_turns,
        seed=review_seed,
    )

    pr_dir = pr_attachments_dir(source_dir, slug)
    pr_dir.mkdir(parents=True, exist_ok=True)
    review_zip_path = pr_dir / review_path.with_suffix(".zip").name
    with zipfile.ZipFile(review_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(review_path, arcname=review_path.name)

    for old_path in (
        hf_dir / "review.html",
        hf_dir / "review.html.zip",
        hf_dir / "PR_DESCRIPTION.md",
        pr_dir / "review.html.zip",
    ):
        if old_path.exists() and not old_path.samefile(review_path):
            old_path.unlink()

    hf_card = render_hf_dataset_card(submission, contract, report)
    (hf_dir / "README.md").write_text(hf_card, encoding="utf-8")

    contrib_dir = repo_root / "contributions" / slug
    contrib_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("submission.json", "contract.json", "validation_report.json"):
        shutil.copy2(hf_dir / fname, contrib_dir / fname)

    stale_review = contrib_dir / "review.html"
    if stale_review.exists():
        stale_review.unlink()

    if (hf_dir / "converter.py").exists():
        shutil.copy2(hf_dir / "converter.py", contrib_dir / "converter.py")

    preflight_audit = audit_contribution(
        contrib_dir,
        repo_root=repo_root,
        verify_hf=False,
        review_html_path=review_path,
    )
    pr_md = render_pr_description(submission, contract, report, audit=preflight_audit)
    (pr_dir / "PR_DESCRIPTION.md").write_text(pr_md, encoding="utf-8")

    if rebuild_site and registry_exists(repo_root) and (repo_root / "portal" / "site").is_dir():
        build_site_catalog(repo_root)

    return contrib_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pack_submission.py",
        description="Validate, pack Hugging Face native Parquet shards (data/*.parquet), generate the HF README and dataset-named preview/ZIP, and stage conflict-free JSON PR artifacts in contributions/<slug>/.",
    )
    parser.add_argument("dataset_dir", type=Path, help="Workspace or staging directory containing rollouts.jsonl, frames/, contract.json, and submission.json")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Path to the ShareRUA git repository root",
    )
    parser.add_argument(
        "--format",
        choices=("auto", "parquet", "legacy_jsonl", "custom_adapter"),
        default="auto",
        help="HF format tier: 'parquet' (recommended standard), 'legacy_jsonl' (compatible rollouts.jsonl + frames/), 'custom_adapter' (zero-reupload index for existing custom HF repos with converter.py + sample preview), or 'auto' (parquet if pyarrow is installed)",
    )
    parser.add_argument(
        "--shard-mb",
        type=int,
        default=DEFAULT_SHARD_MB,
        help=f"Target size per Parquet shard in MiB (default: {DEFAULT_SHARD_MB})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional explicit output directory for the pure Hugging Face upload folder",
    )
    parser.add_argument("--max-episodes", type=int, default=5, help="Episodes to embed in the preview")
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_REVIEW_TURNS,
        help=f"Maximum evenly sampled turns per episode in the preview (default: {DEFAULT_MAX_REVIEW_TURNS}; 0 = all turns)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for preview episode sampling (default: random)")
    parser.add_argument(
        "--preview-site",
        action="store_true",
        help="(Default enabled) Rebuild git-ignored portal/site/ preview files so you can preview your card locally",
    )
    parser.add_argument(
        "--no-preview-site",
        action="store_true",
        help="Skip rebuilding the local git-ignored portal/site/ preview",
    )
    args = parser.parse_args(argv)

    source_dir = resolve_dataset_dir(args.dataset_dir)
    if args.format == "custom_adapter":
        resolved_fmt = "custom_adapter"
    elif args.format == "parquet" or (args.format == "auto" and pyarrow_available()):
        resolved_fmt = "parquet"
    else:
        resolved_fmt = "jsonl_frames"
    if args.format == "auto" and not pyarrow_available():
        print(
            "NOTE: pyarrow is not installed; falling back to legacy rollouts.jsonl + frames/ layout. "
            "Install pyarrow (`pip install pyarrow`) to pack scalable Hugging Face Parquet shards (recommended).",
            file=sys.stderr,
        )

    try:
        contrib_dir = pack_submission(
            args.dataset_dir,
            repo_root=args.repo_root,
            max_review_episodes=args.max_episodes,
            max_review_turns=args.max_turns,
            review_seed=args.seed,
            rebuild_site=not args.no_preview_site,
            output_format=args.format,
            shard_mb=args.shard_mb,
            hf_out_dir=args.out_dir,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    hf_dir = resolve_hf_output_dir(source_dir, contrib_dir.name, resolved_fmt, explicit_out_dir=args.out_dir)
    hf_id = json.loads((hf_dir / "submission.json").read_text(encoding="utf-8")).get(
        "hf_dataset_id", "<your-hf-org>/<dataset-name>"
    )
    review_html_file = hf_dir / (hf_preview_filename(hf_id) or f"{contrib_dir.name}.html")
    preflight = audit_contribution(
        contrib_dir,
        repo_root=args.repo_root,
        verify_hf=False,
        review_html_path=review_html_file,
    )
    pr_dir = pr_attachments_dir(source_dir, contrib_dir.name)
    val_rep = json.loads((hf_dir / "validation_report.json").read_text(encoding="utf-8"))
    print(f"Staged lightweight PR submission files in: {contrib_dir}")
    print(f"HF upload folder (pure dataset files):     {hf_dir}")
    print(f"HF storage format:                         {val_rep.get('storage_format', 'jsonl_frames')}")
    if val_rep.get("parquet_shards"):
        total_mib = sum(int(s.get("size_bytes", 0)) for s in val_rep["parquet_shards"]) / (1024 * 1024)
        print(f"Parquet shards written:                    {len(val_rep['parquet_shards'])} shard(s), {total_mib:.2f} MiB total")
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
            "       python3 -m http.server 8766 -d portal/site   # open http://127.0.0.1:8766/"
        )
    if resolved_fmt == "custom_adapter":
        print(
            f"  2. Existing Hugging Face repo ({hf_id}) requires ZERO re-upload under Custom + Adapter tier.\n"
            f"     Make sure {hf_id} is public (optionally upload contract.json and {review_html_file.name} if you want)."
        )
    else:
        print(
            f"  2. Open-source full dataset folder under YOUR Hugging Face namespace ({hf_id}):\n"
            f"       hf auth login   # once\n"
            f"       hf repo create {hf_id} --repo-type dataset --exist-ok\n"
            f"       hf upload {hf_id} {hf_dir} --repo-type dataset\n"
            "     (For older huggingface_hub installs, replace `hf` with `huggingface-cli`.)"
        )
    print(
        f"  3. Open a PR committing ONLY contributions/{contrib_dir.name}/ (NO .html / .zip / portal/site/data/),\n"
        f"     paste {pr_dir / 'PR_DESCRIPTION.md'}, and drag & drop\n"
        f"     {review_zip_file} into the PR description or comment."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
