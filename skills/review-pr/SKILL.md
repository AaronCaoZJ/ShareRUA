---
name: review-pr
description: Maintainer agent workflow for auditing incoming ShareRUA Pull Requests, verifying external Hugging Face datasets, inspecting review.html from PR attachment or HF, and preparing HF Collection inclusion.
---

# Maintainer Skill: Agent-Assisted PR Review (`contributions/<slug>/`)

Use this skill when a maintainer asks Claude Code or Codex to review an incoming community Pull Request or a `contributions/<slug>/` submission.

---

## 1. Check Git Diff Scope (Security, Repo Size & Conflict Hygiene)

Run `git diff --name-status origin/main...HEAD` (or inspect the PR file list):
- **Allowed paths**: A normal dataset contribution PR should **only** add or update lightweight files inside `contributions/<slug>/`: `submission.json`, `contract.json`, `validation_report.json`, and optional `converter.py` / `README.md` (**total ≤ 1 MiB, zero `.html` or `.zip` files**).
- **Flag immediately** if a data PR commits `review.html` (must be attached as `review.html.zip` in the PR conversation and uploaded to HF instead), modifies `.github/workflows/`, `sharerua/`, `registry/wishlist.json`, or manually edits `docs/data/*` / `docs/reviews/*` (note: `docs/` is rebuilt automatically by CI on merge by fetching `review.html` from HF).

---

## 2. Run Deterministic PR & Hugging Face Remote Audit

Run the built-in audit command (either fetching `review.html` directly from the contributor's public HF repo via `--verify-hf`, or passing the local unzipped `review.html` downloaded from the PR conversation's `review.html.zip` attachment):

```bash
# Option A: Fetch & verify rollouts.jsonl SHA256 + review.html directly from contributor's HF repo
python3 -m sharerua audit-pr contributions/<slug> --verify-hf --markdown

# Option B: Also audit the unzipped review.html downloaded from the PR conversation attachment
python3 -m sharerua audit-pr contributions/<slug> --verify-hf --review-html /tmp/review.html --markdown
```

This deterministically verifies:
1. Required JSON files exist, PR directory footprint is `≤ 1 MiB`, and **zero `.html` / `.zip` / raw media files** were committed to Git.
2. `validation_report.json` has `"status": "PASS"`.
3. The Contributor's Hugging Face dataset (`submission.json -> hf_dataset_id`, hosted under the contributor's own HF user/org) is **public**, contains `rollouts.jsonl` and `review.html`, and its Hugging Face LFS SHA256 matches `validation_report.json -> hashes.rollouts_jsonl_sha256`.
4. `review.html` embeds real images, matches `contract.json` cameras, and has zero `<think>` / GT action leakage in `user_text`.

---

## 3. Agent Semantic & Physical Plausibility Review

Deterministic checks cannot catch physical sign flips or hallucinated rationales. Inspect `contract.json`, `submission.json`, and the sampled episodes inside the contributor's `review.html` (downloaded from the PR's `review.html.zip` attachment or fetched from HF):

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
- **Verdict**: `APPROVE`, `REQUEST_CHANGES`, or `REPLACE`
- **Automated Audit Summary**: Output of `sharerua audit-pr`
- **Physical & Visual Spot-Check Findings**: Specific observations on `contract.json`, gripper/axis consistency, `<think>` quality, and holdout safety
- **Post-Merge Collection Step**: Remind the maintainer to add `https://huggingface.co/datasets/<hf_dataset_id>` into the official **`https://huggingface.co/shareRUA` Collection** once merged!

### Verdict definitions

| Verdict | Meaning |
|---|---|
| `APPROVE` | The submission is sound as it stands. |
| `REQUEST_CHANGES` | Fixable defects; the contributor revises the same submission. |
| `REPLACE` | The defects are structural — wrong physical contract throughout, pervasive CoT leakage, contaminated holdout, or a dataset that a higher-quality version already supersedes. The submission should be retired rather than patched. |

---

## 5. Replacement PRs (`contribution_type: replacement_dataset`)

A contributor may submit a higher-quality version of an already-merged dataset instead of trying to repair someone else's directory. Audit it like any other PR, then add the checks below.

### 5.1 Validate the declaration

`sharerua audit-pr` already enforces that `supersedes` names a different slug, carries a `quality_issue` from the allowed set, and includes an evidence-based `reason`. Read that reason critically:

- Does it name concrete, checkable evidence (affected episodes, measured unit mismatch, a failing deterministic check), or is it a vague quality claim?
- Is `quality_issue` the *root cause*? "Low coverage" cannot justify replacing data whose contract is simply wrong.
- Point to the concrete defect inside the original `review.html` when you can. A replacement justified only by the replacer's opinion is grounds for `REQUEST_CHANGES`.

### 5.2 Confirm the replacement is actually better

Run the same audit against the original contribution and compare. A replacement must not regress any of: physical contract correctness, holdout isolation, `<think>` grounding, `cot_source` honesty, or episode/turn coverage. Improving one dimension while silently losing another is a regression, not a replacement.

### 5.3 Drive the three-party discussion

A replacement is never merged on the replacer's word alone.

1. **Notify the original contributor.** Post the concrete findings in the PR and @-mention the original author recorded in the superseded `submission.json -> contributors`. Give them a stated window (default **7 days**) to respond with a rebuttal or a self-fix.
2. **Record the outcome in the PR.** Either the original author agrees, or they rebut and the maintainer adjudicates on evidence. Silence after the window does not block the decision, but the notification itself must be verifiable in the thread — link it in `supersedes.discussion_url`.
3. **Maintainer decides.** The maintainer holds the final call and must state the evidence they relied on. Do not present a replacement as approved because nobody objected.

If the original author offers to fix the defect themselves, prefer `REQUEST_CHANGES` on the original over a replacement — it keeps attribution and history clean.

### 5.4 Merge checklist for a replacement

After the PR merges, the maintainer (not the contributor) must:

1. Set `superseded_by: "<new_slug>"` in `contributions/<old_slug>/submission.json`. This is what removes the old version's episodes from benchmark totals and its collection flag.
2. Set `in_sharerua_collection: false` on the old submission and remove the old dataset from the `huggingface.co/shareRUA` Collection. **Leave the Hugging Face repo itself online** — ownership and citations stay with its author.
3. Add the new `https://huggingface.co/datasets/<new_hf_dataset_id>` to the Collection.
4. Confirm the old entry still appears on the Contributors Wall with its historical episode count, marked as replaced.

Never let a contributor's PR write `superseded_by` into another contributor's directory. The audit flags `contributions/<other-slug>/` modifications for exactly this reason.

