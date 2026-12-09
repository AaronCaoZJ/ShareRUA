"""Package a validated dataset for Hugging Face upload and ShareRUA GitHub PR."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any
import zipfile

from sharerua.review_builder import build_review_html
from sharerua.site_builder import build_site_catalog
from sharerua.validate import validate_dataset


def render_hf_dataset_card(
    submission: dict[str, Any],
    contract: dict[str, Any],
    report: dict[str, Any],
) -> str:
    stats = report.get("stats", {})
    cameras = contract.get("cameras", [])
    state_fields = contract.get("state_spec", {}).get("fields", [])
    action_fields = contract.get("action_spec", {}).get("fields", [])
    license_id = submission.get("license", "mit").lower()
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

{submission.get("summary", "Multi-turn Robot-Use Agent (RUA) trajectory dataset for RUA / VLA supervised fine-tuning (SFT).")}

Part of the **[ShareRUA Open Trajectory Ecosystem](https://github.com/shareRUA/shareRUA)** (collected under **[Hugging Face `shareRUA`](https://huggingface.co/shareRUA)**).

- **Benchmark / Suite**: `{submission.get("benchmark_id")}`
- **Contribution Type**: `{submission.get("contribution_type", "new_dataset")}`
- **Source Track**: `{submission.get("source_track")}` (`cot_source: {submission.get("cot_source")}`)
- **Embodiment**: `{contract.get("embodiment")}`
- **Contributors**: {contributors}
- **ShareRUA Validation**: `{report.get("status")}` (`episodes={stats.get("episodes", 0)}`, `supervised_turns={stats.get("supervised_turns", 0)}`)
- **Evaluation Holdout Verified**: `{submission.get("holdout_verified")}` — {submission.get("holdout_statement", "Verified clean of held-out evaluation seeds.")}

## Visual Trajectory Inspection

Open **`review.html`** in this repository locally in any browser to inspect multi-camera observations, physical states, `<think>` rationales, and supervised actions turn-by-turn.

## Physical Observation & Action Contract (`contract.json`)

### Cameras (Order in `user` Turns)

| Camera ID | Role | Resolution |
| --- | --- | --- |
{cam_rows}

### State Specification (`{contract.get("state_spec", {}).get("coordinate_frame", "base")}`)

| Field | Shape | Unit | Description |
| --- | --- | --- | --- |
{state_rows}

### Action Specification (`{contract.get("action_spec", {}).get("control_mode", "action")}`, frame `{contract.get("action_spec", {}).get("coordinate_frame", "base")}`)

| Field | Shape | Unit | Description |
| --- | --- | --- | --- |
{action_rows}

## Example SFT Usage

`rollouts.jsonl` follows a standard multi-turn multimodal chat format for RUA / VLA supervised fine-tuning (SFT). Example launch with [StarRUA](https://github.com/starVLA/starVLA/tree/main/starRUA):

```bash
export STARVLM_MODEL=./models/Qwen3.5-9B
export ROLLOUT_JSONL=/path/to/{submission.get("slug", "dataset")}/rollouts.jsonl

torchrun --standalone --nproc-per-node=1 --module starVLA.training.train_starRUA \\
  --config_yaml starRUA/train_files/config/qwen35.yaml
```
"""


def pack_submission(
    dataset_dir: Path,
    repo_root: Path,
    max_review_episodes: int = 5,
    rebuild_site: bool = False,
) -> Path:
    dataset_dir = dataset_dir.resolve()
    repo_root = repo_root.resolve()

    report = validate_dataset(dataset_dir, write_report=True)
    if report["status"] != "PASS":
        raise ValueError(
            f"Dataset validation FAILED with {report['error_count']} error(s); fix errors before packing."
        )

    submission_path = dataset_dir / "submission.json"
    if not submission_path.exists():
        raise FileNotFoundError(
            f"Missing {submission_path}. Create submission.json (see spec/submission.schema.json) before packing."
        )

    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    contract = json.loads((dataset_dir / "contract.json").read_text(encoding="utf-8"))
    slug = submission["slug"]

    review_path = build_review_html(dataset_dir, max_episodes=max_review_episodes)
    review_zip_path = dataset_dir / "review.html.zip"
    with zipfile.ZipFile(review_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(review_path, arcname="review.html")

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

    if rebuild_site and (repo_root / "registry" / "wishlist.json").exists():
        build_site_catalog(repo_root)

    return contrib_dir
