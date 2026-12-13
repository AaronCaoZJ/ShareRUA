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
6. **Write natural, non-defensive dataset descriptions**: when drafting `submission.json -> summary` or customizing the Hugging Face `README.md`, open plainly with **data source** (robot/environment, task, collection method) and **data status** (scale, split, CoT status, storage format, quickstart). Do not lead with defensive disclaimers, cap justifications, legal hedges, or internal ShareRUA audit fields; place processing caveats, filtering details, and long specs in lower sections (no rigid README format is forced; `--keep-readme` preserves a custom `README.md`).
7. When the user worries about conflicts, eval data, ownership, or credit, answer from [collection-policy.md](../../docs/collection-policy.md), [submission.md](../../docs/submission.md), and the incentives section of the root `README.md`.

---

## Step 0: Resume or Greet

Look in `workspace/` first. If a dataset is in progress, summarize what exists (`staging/`, `hf_dataset/data/*.parquet` or `rollouts.jsonl`, `contract.json`, `validation_report.json`, `<dataset-name>.html`, and `pr_attachments/PR_DESCRIPTION.md`) and offer to continue from the next unfinished step.

Otherwise greet the user, show the roadmap, and start Step 1:

`[1/5 Inspect] -> [2/5 Confirm] -> [3/5 Sample check] -> [4/5 Full conversion] -> [5/5 Upload & PR]`

---

## Step 1: Light Intake + Probe

Ask:
1. Where is the raw data (local path or an existing Hugging Face / public dataset link)?
2. Which benchmark or robot setup, and how were trajectories produced (eval rollouts, RL rollouts, teleop, scripted demos)? Do they already contain reasoning or tool calls?
3. Train split, eval split, or both? For real robots: completed tasks, partial progress, or both?

Then follow [`skills/1-inspect-contract`](../1-inspect-contract/SKILL.md) to probe the files, match the registry, and check existing contributions on the same benchmark.

### When the Contributor Already Has a Hugging Face Repo (Three-Tier Soft Constraint)

Many contributors already host data on Hugging Face (either as `rollouts.jsonl + frames/` or in a custom layout such as LeRobot, HDF5, tar/zip, or custom folders). **Recommend unified ShareRUA Parquet, explain why, and ask. Never force or silently overwrite:**
1. Inspect the existing repo first (file count, total size, current layout, commit history).
2. Explain plainly what ShareRUA is standardizing: packing trajectories into Hugging Face native Parquet shards (`data/<split>-00000-of-000XX.parquet` with embedded `Sequence(Image)` bytes) avoids tens of thousands of loose frame files, unlocks Hugging Face Dataset Viewer, and gives downstream users one `datasets.load_dataset(..., streaming=True)` interface (while still allowing lossless unpack back to `rollouts.jsonl + frames/` via `datakit/scripts/unpack_parquet.py`).
3. Make clear that **Parquet is strongly recommended, not mandatory**, and offer the three ShareRUA format tiers for the user to choose:
   - **Tier 1: `Parquet Standard` (Recommended, default)**: Convert/repack locally into `workspace/<slug>/staging/`, validate & visually preview, then pack `workspace/<slug>/hf_dataset/data/*.parquet`. After the user inspects the packed result, ask where to publish (overwrite original `main`, push to a separate branch, or publish to a new HF repo).
   - **Tier 2: `JSONL Compatible` (`--format legacy_jsonl`)**: If the repo already uses `rollouts.jsonl + frames/` and the user prefers not to repack, keep it as-is and just ensure `contract.json`, `submission.json`, and `<dataset-name>.html` are complete.
   - **Tier 3: `Custom + Adapter` (`--format custom_adapter`, zero re-upload)**: If the repo is in a custom format and the user does not want to re-upload large data, keep the existing public HF repo untouched. Convert only a 3-5 episode verified sample locally with a reproducible `converter.py`, pass `validate.py`, generate `<dataset-name>.html`, and stage `submission.json` + `contract.json` + `validation_report.json` + `converter.py` in `contributions/<slug>/`.
4. Whenever upgrading an existing HF repo in place, record the pre-conversion commit URL in `source_dataset_url` / `dataset_meta.notes` so previous files remain preserved in Git history.

---

## Step 2: Confirmation Card

Present a short Markdown card, splitting **observed from files** vs **please confirm**:
- identity & format tier: `slug`, `benchmark_id`, chosen format tier (`Parquet Standard` recommended / `JSONL Compatible` / `Custom + Adapter`), `dataset_split`, `source_track`, `data_origin`, `rollout_method`, `cot_pattern`, `outcome_tier` (real robots), and lane status;
- cameras in order with resolutions;
- physical contract: frame, units, quaternion order, delta/absolute, gripper sign, chosen action space and turn granularity;
- attribution: contributor names, affiliations, GitHub/HF handles, target HF repo, license.

Wait for approval or corrections.

---

## Step 3: Sample Check (2-3 Episodes)

1. Write `contract.json`, `submission.json`, and `converter.py` (with a `--limit` option) outputting `rollouts.jsonl` + `frames/` into `workspace/<slug>/staging/`, following [`skills/2-convert-rollouts`](../2-convert-rollouts/SKILL.md) (and [`skills/3-keyframe-rationale`](../3-keyframe-rationale/SKILL.md) if adding rationales).
2. Convert 2-3 episodes, then run:
   ```bash
   python3 datakit/scripts/validate.py workspace/<slug>
   python3 datakit/scripts/build_review.py workspace/<slug> --max-episodes 3
   ```
3. Fix errors until `PASS`.
4. Give the user the path to `workspace/<slug>/staging/<dataset-name>.html` and ask for a 30-second check: camera order correct? USER panel free of leakage? ASSISTANT actions and gripper sign match the images?

Wait for the green light.

---

## Step 4: Full Conversion (Skip for `Custom + Adapter`)

- For **Tier 1 (`Parquet Standard`)** and **Tier 2 (`JSONL Compatible`)**: convert everything, then run `validate.py` and `build_review.py --max-episodes 5` again. Report episodes, supervised turns, unique layouts, max episodes per layout, status, and any warnings in plain words.
- For **Tier 3 (`Custom + Adapter`)**: skip bulk conversion. Ensure `workspace/<slug>/staging/converter.py` is clean and reproducible end-to-end against the public HF repo, and confirm 3-5 representative sample episodes pass `validate.py` and look clean in `<dataset-name>.html`.

---

## Step 5: Package, Preview, Upload, PR

1. Run `pack_submission.py` for the user's chosen tier:
   - Tier 1 (`Parquet Standard`, default): `python3 datakit/scripts/pack_submission.py workspace/<slug>` (packs `staging/` into `workspace/<slug>/hf_dataset/data/*.parquet` with zero loose `frames/`, builds `<dataset-name>.html`, stages `contributions/<slug>/`, and refreshes local git-ignored `portal/site/`).
   - Tier 2 (`JSONL Compatible`): `python3 datakit/scripts/pack_submission.py workspace/<slug> --format legacy_jsonl`.
   - Tier 3 (`Custom + Adapter`, zero re-upload): `python3 datakit/scripts/pack_submission.py workspace/<slug> --format custom_adapter` (stages `submission.json`, `contract.json`, sample-verified `validation_report.json`, and `converter.py` into `contributions/<slug>/`, and builds the sample HTML for local inspection).
2. Offer the user an optional local portal preview (`python3 -m http.server 8766 -d portal/site`) so they can see how their card, format tier badge, stats, and `<dataset-name>.html` will appear on the homepage; remind them that `portal/site/data/`, `portal/site/reviews/`, and `portal/site/contracts/` are git-ignored and will not enter the PR (official `⭐ HF shareRUA` certification is added by maintainers in `portal/registry/verified.json` upon merge).
3. **If the data came from an existing Hugging Face repo and was converted/repacked (Tier 1 / Tier 2)**, show the before/after summary (file count, shard count, total size) and explicitly ask where the user wants to publish before giving upload commands:
   - **Option A (Overwrite existing release on `main`)**: replace old loose files with clean `data/*.parquet` + metadata (keeping the previous commit link in `source_dataset_url` / `README.md` so nothing in history is lost);
   - **Option B (Publish to a new Hugging Face repo)**: e.g. `<org>/<dataset>-sharerua`, leaving the original repo untouched;
   - **Option C (Push to a separate branch)**: e.g. `sharerua` on the existing Hugging Face repo, leaving `main` untouched.
   *(For Tier 3 `Custom + Adapter`, no HF re-upload is needed; just confirm the existing HF repo is public.)*
4. Check whether `hf` (or `huggingface-cli`) is installed and logged in, then give the upload commands from [submission.md](../../docs/submission.md#3-packaging-upload-and-pr).
5. After the user uploads (or confirms their public HF repo for `Custom + Adapter`), offer to run `python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --markdown`.
6. Give the final steps: `git status` shows only `contributions/<slug>/`; commit it; open the PR with `workspace/<slug>/pr_attachments/PR_DESCRIPTION.md`. Include the hosted HTML preview link, or describe how to reproduce a custom adapter sample locally.
7. Congratulate them and mention what happens after merge (Maintainer adds to HF Collection + `portal/registry/verified.json`, CI rebuilds the live portal, Contributors Wall, Technical Report).
