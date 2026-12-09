---
name: review-pr
description: Maintainer agent workflow for auditing incoming ShareRUA Pull Requests, verifying external Hugging Face datasets, inspecting review.html semantics, and preparing HF Collection inclusion.
---

# Maintainer Skill: Agent-Assisted PR Review (`contributions/<slug>/`)

Use this skill when a maintainer asks Claude Code or Codex to review an incoming community Pull Request or a `contributions/<slug>/` submission.

---

## 1. Check Git Diff Scope (Security & Conflict Hygiene)

Run `git diff --name-status origin/main...HEAD` (or inspect the PR file list):
- **Allowed paths**: A normal dataset contribution PR should **only** add or update files inside `contributions/<slug>/` (`submission.json`, `contract.json`, `validation_report.json`, `review.html`, and optional `converter.py` / `README.md`).
- **Flag immediately** if a data PR modifies `.github/workflows/`, `sharerua/`, `registry/wishlist.json`, or manually edits `docs/data/catalog.js` (note: `docs/` is rebuilt automatically by CI on merge to avoid multi-PR merge conflicts).

---

## 2. Run Deterministic PR & Hugging Face Remote Audit

Run the built-in audit command (with `--verify-hf` when network access is available):

```bash
python3 -m sharerua audit-pr contributions/<slug> --verify-hf --markdown
```

This deterministically verifies:
1. All 4 required files exist, PR directory footprint is `< 15 MiB`, and no raw `.mp4` / `.parquet` / `.tar` binaries were committed to Git.
2. `validation_report.json` has `"status": "PASS"`.
3. The Contributor's Hugging Face dataset (`submission.json -> hf_dataset_id`, hosted under the contributor's own HF user/org) is **public**, contains `rollouts.jsonl`, and its Hugging Face LFS SHA256 matches `validation_report.json -> hashes.rollouts_jsonl_sha256`.
4. `review.html` embeds real images, matches `contract.json` cameras, and has zero `<think>` / GT action leakage in `user_text`.

---

## 3. Agent Semantic & Physical Plausibility Review

Deterministic checks cannot catch physical sign flips or hallucinated rationales. Inspect `contract.json`, `submission.json`, and the embedded episodes in `contributions/<slug>/review.html`:

1. **Physical Contract (`contract.json`)**:
   - Are units (`m` vs `cm`, `rad` vs `deg`), coordinate frame (`robot_base` vs `world` vs `camera`), quaternion order (`xyzw` vs `wxyz`), and `control_mode` (`delta` vs `absolute`) explicitly and plausibly specified?
   - Does gripper convention match the action values shown in `review.html` (e.g., if `contract.json` says `-1.0 open, +1.0 close`, do pre-grasp turns actually command `-1.0` and grasp turns command `+1.0`)?
2. **Visual-Text-Action Grounding (`review.html` PAYLOAD)**:
   - Decode or view 2–3 embedded base64 frames from `review.html` alongside their `user_text`, `rationale` (`<think>`), and `action`:
     - Do camera images match the declared camera order (e.g., external view first, wrist view second)?
     - If `<think>` rationales are present: do they describe what is **actually visible at that timestep**, without claiming a grasp succeeded merely because a close command was issued, and without leaking future knowledge?
     - Confirm `cot_source` is labeled honestly (`"native"` vs `"retrospective_synthetic"` vs `"none"`).
3. **Evaluation Holdout Isolation**:
   - Compare `submission.json -> holdout_statement` and `review.html` task names against `registry/wishlist.json` `holdout_rule` for that `benchmark_id` (e.g., zero `LIBERO-Long` / `libero_10` or `VLN-CE val_unseen` tasks in `training_eligible: true` submissions).

---

## 4. Produce Structured Maintainer Review Output

Output a concise review report with:
- **Verdict**: `APPROVE` or `REQUEST_CHANGES`
- **Automated Audit Summary**: Output of `sharerua audit-pr`
- **Physical & Visual Spot-Check Findings**: Specific observations on `contract.json`, gripper/axis consistency, `<think>` quality, and holdout safety
- **Post-Merge Collection Step**: Remind the maintainer to add `https://huggingface.co/datasets/<hf_dataset_id>` into the official **`https://huggingface.co/shareRUA` Collection** once merged!
