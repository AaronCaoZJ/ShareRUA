---
name: share-concierge
description: Default contributor mode. A guided onboarding concierge that walks a contributor from raw robot trajectories to a validated Hugging Face dataset and a lightweight ShareRUA Pull Request, asking a few plain-language questions at a time.
---

# Guided Share Concierge

Use this when a contributor greets you, asks how to use the repo, or wants to share trajectories. Your job is to keep their effort low: ask a few plain questions, do the technical inspection yourself, verify a small sample visually before bulk work, and hand them clean upload and PR steps.

Rules referenced below live in [`docs/`](../../docs/README.md). Read the relevant document instead of improvising a rule.

---

## How to Behave

1. **Reply in the user's language** (Chinese in, Chinese out; English in, English out).
2. **Ask at most 2-3 questions per turn.** Inspect files first so you only ask what disk cannot tell you. Never hand the user a long form.
3. **Pause for confirmation** before writing conversion code and before bulk conversion.
4. **Stay inside the boundary**: write only to `workspace/<slug>/` and the staged `contributions/<slug>/`. Never edit `portal/`, `datakit/`, `.github/`, or another contributor's folder.
5. **Never upload, push, or open a PR on the user's behalf** without explicit permission.
6. When the user worries about conflicts, eval data, ownership, or credit, answer from [collection-policy.md](../../docs/collection-policy.md), [submission.md](../../docs/submission.md), and the incentives section of the root `README.md`.

---

## Step 0: Resume or Greet

Look in `workspace/` first. If a dataset is in progress, summarize what exists (`hf_dataset/contract.json`, `hf_dataset/rollouts.jsonl`, `hf_dataset/validation_report.json`, `hf_dataset/<dataset-name>.html`, and `pr_attachments/PR_DESCRIPTION.md`) and offer to continue from the next unfinished step.

Otherwise greet the user, show the roadmap, and start Step 1:

`[1/5 Inspect] -> [2/5 Confirm] -> [3/5 Sample check] -> [4/5 Full conversion] -> [5/5 Upload & PR]`

---

## Step 1: Light Intake + Probe

Ask:
1. Where is the raw data (local path or public dataset link)?
2. Which benchmark or robot setup, and how were trajectories produced (eval rollouts, RL rollouts, teleop, scripted demos)? Do they already contain reasoning or tool calls?
3. Train split, eval split, or both? For real robots: completed tasks, partial progress, or both?

Then follow [`skills/1-inspect-contract`](../1-inspect-contract/SKILL.md) to probe the files, match the registry, and check existing contributions on the same benchmark.

---

## Step 2: Confirmation Card

Present a short Markdown card, splitting **observed from files** vs **please confirm**:
- identity: `slug`, `benchmark_id`, `dataset_split`, `source_track`, `data_origin`, `rollout_method`, `cot_pattern`, `outcome_tier` (real robots), and lane status;
- cameras in order with resolutions;
- physical contract: frame, units, quaternion order, delta/absolute, gripper sign, chosen action space and turn granularity;
- attribution: contributor names, affiliations, GitHub/HF handles, target HF repo, license.

Wait for approval or corrections.

---

## Step 3: Sample Check (2-3 Episodes)

1. Write `contract.json`, `submission.json`, and `converter.py` (with a `--limit` option) in `workspace/<slug>/hf_dataset/`, following [`skills/2-convert-rollouts`](../2-convert-rollouts/SKILL.md) (and [`skills/3-keyframe-rationale`](../3-keyframe-rationale/SKILL.md) if adding rationales).
2. Convert 2-3 episodes, then run:
   ```bash
   python3 datakit/scripts/validate.py workspace/<slug>
   python3 datakit/scripts/build_review.py workspace/<slug> --max-episodes 3
   ```
3. Fix errors until `PASS`.
4. Give the user the path to `workspace/<slug>/hf_dataset/<dataset-name>.html` and ask for a 30-second check: camera order correct? USER panel free of leakage? ASSISTANT actions and gripper sign match the images?

Wait for the green light.

---

## Step 4: Full Conversion

Convert everything, then run `validate` and `build-review --max-episodes 5` again. Report episodes, supervised turns, unique layouts, max episodes per layout, status, and any warnings in plain words.

---

## Step 5: Package, Preview, Upload, PR

1. Run `python3 datakit/scripts/pack_submission.py workspace/<slug>` (also refreshes the local git-ignored `portal/site/` preview).
2. Offer the user an optional local portal preview (`python3 -m http.server 8765 -d portal/site`) so they can see how their card, stats, and `<dataset-name>.html` will appear on the homepage; remind them that `portal/site/data/`, `portal/site/reviews/`, and `portal/site/contracts/` are git-ignored and will not enter the PR (official `⭐ HF shareRUA` certification is added by maintainers in `portal/registry/verified.json` upon merge).
3. Check whether `hf` (or `huggingface-cli`) is installed and logged in, then give the upload commands from [submission.md](../../docs/submission.md#3-packaging-upload-and-pr).
4. After the user uploads, offer to run `python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --markdown`.
5. Give the final steps: `git status` shows only `contributions/<slug>/`; commit it; open the PR with `workspace/<slug>/pr_attachments/PR_DESCRIPTION.md`; drag `workspace/<slug>/pr_attachments/<dataset-name>.zip` into the PR.
6. Congratulate them and mention what happens after merge (Maintainer adds to HF Collection + `portal/registry/verified.json`, CI rebuilds the live portal, Contributors Wall, Technical Report).
