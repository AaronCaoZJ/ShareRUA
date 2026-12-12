# Submission: Metadata, Hosting, and Pull Requests

This is the single source of truth for `submission.json`, what goes to Hugging Face versus Git, how a PR is reviewed, and how replacements work. Schema: [schemas/submission.schema.json](schemas/submission.schema.json).

---

## 1. `submission.json`

| Field | Required | Notes |
| --- | --- | --- |
| `schema_version` | yes | `"sharerua.submission.v1"` |
| `slug` | yes | `^[a-z0-9][a-z0-9_-]{2,63}$`; also the PR folder name `contributions/<slug>/` |
| `title`, `summary` | title yes | Short human-readable description |
| `benchmark_id` | yes | An id from [`registry/benchmarks/`](../registry/benchmarks/) or `custom_<name>` |
| `contribution_type` | no | `new_dataset` (default), `public_dataset_conversion`, `keyframe_rationale_augmentation`, `replacement_dataset` |
| `source_track`, `cot_source` | yes | See [data-format.md](data-format.md#2-source-tracks-source_track) |
| `dataset_split`, `training_eligible` | recommended | See [collection-policy.md](collection-policy.md#4-train-vs-eval-splits) |
| `contributors` | yes | List of `{name, github, hf, affiliation}`; used for the Contributors Wall and Technical Report co-authorship |
| `hf_dataset_id` | yes | `<your-org-or-user>/<dataset-name>` under **your own** Hugging Face namespace |
| `license` | yes | e.g. `MIT`, `Apache-2.0`, `CC-BY-4.0` |
| `holdout_verified`, `holdout_statement` | verified yes | Confirms train/eval separation was checked |
| `source_dataset_url` | no | For public dataset conversions |
| `dataset_meta` | yes | See below |

No placeholders: `datakit/scripts/validate.py` rejects `TODO`, `<your-hf-org>`, and similar unfinished values in `title`, `hf_dataset_id`, and contributor names, and requires `hf_dataset_id` to contain a `/`.

### `dataset_meta`

| Field | Requirement | Values / example |
| --- | --- | --- |
| `data_origin` | required | `evaluation_rollout`, `rl_rollout`, `teleop_demo`, `scripted_demo`, `public_dataset_conversion`, `other` |
| `rollout_method` | recommended | Short method label, e.g. `zero_shot_vlm`, `grpo_rl_rollout`, `human_teleop`, `code_as_policy` |
| `cot_pattern` | recommended | See the list below |
| `outcome_tier` | required for real robots | `success_complete`, `goal_directed_partial`, `split_by_episode_meta` ([collection-policy.md](collection-policy.md#5-real-robot-outcome-tiers)) |
| `harness`, `policy_or_agent`, `environment`, `task_families` | recommended | e.g. `starRoboEval`, `Qwen3.5-9B SFT`, `LIBERO` or `real`, `["pick_and_place"]` |
| `success_filter` | recommended | `success_only`, `goal_directed_partial`, `includes_failures`, `recovery_branches`, `unfiltered` |
| `collection_period`, `language`, `notes`, `cot_pattern_note` | optional | e.g. `2026-12`, `en` |

`cot_pattern` values:
- `none_direct_action`: actions only, no `<think>`.
- `stepwise_visual_cot`: turn-by-turn visual reasoning from online policy or evaluation rollouts.
- `keyframe_rationale`: grounded rationales attached to sparse demonstration keyframes.
- `error_recovery_branch`: failure detection, recovery, or replanning traces.
- `code_execution_trace`: programmatic control, tool use, and execution receipts.
- `subtask_plan_cot`: long-horizon subtask decomposition and progress tracking.
- `other`: describe it in `cot_pattern_note`.

Leave uncertain optional fields empty rather than guessing.

---

## 2. What Goes Where

Use the repository name from `hf_dataset_id` as the file stem, preserving its case. For `my-org/my-dataset`, upload `my-dataset.html` at the root of the Hugging Face dataset repository and attach `my-dataset.zip` (containing `my-dataset.html`) to the PR.

| Location | Contents |
| --- | --- |
| **Your Hugging Face dataset repo** (`workspace/<slug>/hf_dataset/`) | Pure dataset files: `rollouts.jsonl`, `frames/`, `contract.json`, `submission.json`, `validation_report.json`, `<dataset-name>.html`, `README.md` (optional `converter.py`) |
| **Git PR: `contributions/<slug>/`** | Only `submission.json`, `contract.json`, `validation_report.json`, and optional `converter.py`. Total `<= 1 MiB`, no `.html`, no `.zip`, no media |
| **PR conversation** (`workspace/<slug>/pr_attachments/`) | Paste `PR_DESCRIPTION.md` and drag & drop `<dataset-name>.zip` so reviewers can open the viewer without downloading the dataset |

A data PR touches exactly one `contributions/<slug>/` folder and nothing else (not `site/`, `registry/`, `sharerua/`, `.github/`, or another contributor's folder). CI enforces this. Proposing a new benchmark is a separate PR type, see [`registry/README.md`](../registry/README.md).

---

## 3. Packaging, Upload, and PR

```bash
# Validates, builds the dataset-named HTML preview and ZIP, the HF README.md and PR_DESCRIPTION.md,
# stages contributions/<slug>/, refreshes the local git-ignored site/ preview,
# and runs a local audit-pr preflight
python3 datakit/scripts/pack_submission.py workspace/<slug>

# Optional: preview how your card and <dataset-name>.html look on the portal locally
# (generated site/data/, site/reviews/, site/contracts/ are git-ignored and never enter the PR)
python3 -m http.server 8765 -d site

# Upload the full dataset folder to your own namespace (older installs: use huggingface-cli)
hf auth login
hf repo create <your-org>/<dataset-name> --repo-type dataset --exist-ok
hf upload <your-org>/<dataset-name> workspace/<slug>/hf_dataset --repo-type dataset

# Optional: check that the public HF repo matches your validation receipt
python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --markdown
```

Then commit only `contributions/<slug>/`, open a PR with the contents of `workspace/<slug>/pr_attachments/PR_DESCRIPTION.md`, and attach `workspace/<slug>/pr_attachments/<dataset-name>.zip`.

---

## 4. Review

To inspect the full portal with an open PR applied, download its `portal-preview` artifact from the Actions run in `rua-index/ShareRUA`. The [local preview instructions](../../README.md#preview-the-portal-in-the-contribution-repository) cover your working copy, an open PR and the merged branch.

On every PR, CI runs `portal/scripts/audit_pr.py --verify-hf`, which checks:
1. Required JSON files exist, the folder is `<= 1 MiB`, and no `.html` / `.zip` / media was committed.
2. `validation_report.json` reports `PASS`.
3. Lane coexistence and Wave-1 caps against the registry and existing contributions ([collection-policy.md](collection-policy.md#2-lanes-and-parallel-coexistence)).
4. The HF repo is public, contains `rollouts.jsonl` and `<dataset-name>.html`, and its LFS SHA256 matches the receipt.
5. `<dataset-name>.html` embeds real images, matches the declared cameras, and has no leakage in user text.

Maintainers then spot-check physical plausibility and visual grounding in `<dataset-name>.html` and give one of three verdicts:

| Verdict | Meaning |
| --- | --- |
| `APPROVE` | Maintainer adds the dataset to `huggingface.co/shareRUA`, records its `slug` in maintainer-only `registry/verified.json`, and merges in one step. CI then rebuilds the portal and Contributors Wall. |
| `REQUEST_CHANGES` | Fixable defects; revise the same submission. |
| `REPLACE` | Structural defects (wrong contract throughout, pervasive leakage, contaminated train/eval split, or superseded by a better version). |

Official certification fields (`in_sharerua_collection`, `superseded_by`) live exclusively in maintainer-only [`registry/verified.json`](../registry/verified.json), never in a contributor's `submission.json`. Contributors may preview their submission locally via `pack-submission --preview-site`, while official certification happens only when a maintainer merges. The maintainer procedure is in [`skills/maintainer-review-pr`](../skills/maintainer-review-pr/SKILL.md).

---

## 5. Replacing an Existing Submission

If an existing dataset has contract errors, CoT leakage, split contamination, or similar defects and you have a better version:

- Submit your own `contributions/<new_slug>/` with `contribution_type: "replacement_dataset"` and a `supersedes` object: `slug` of the old submission, `quality_issue` (`physical_contract_errors`, `cot_leakage`, `holdout_contamination`, `wrong_action_units`, `fabricated_rationales`, `low_coverage`, `other`), an evidence-based `reason`, and a `discussion_url`.
- Never edit the old contributor's folder.
- Maintainers notify the original author (default 7-day window), weigh the evidence, and decide. The replacement must not regress contract correctness, split isolation, CoT grounding, or coverage.
- If replaced, the maintainer records `superseded_by: "<new_slug>"` and `in_sharerua_collection: false` on the old slug in `registry/verified.json` (without modifying the original author's `contributions/<old_slug>/`). The old Hugging Face repo stays online and the original author keeps their credit on the Contributors Wall.
