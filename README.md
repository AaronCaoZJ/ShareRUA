<h1 align="center">ShareRUA: Open Robot Interaction Data Hub</h1>

<p align="center">
  <b>Open community hub collecting, validating, and sharing multi-turn robot &amp; embodied-agent trajectories</b>
</p>

<p align="center">
  <a href="https://sharerua.github.io/"><img src="https://img.shields.io/badge/Community_Hub-sharerua.github.io-2563eb?style=for-the-badge" alt="Community Hub"></a>
  <a href="https://huggingface.co/shareRUA"><img src="https://img.shields.io/badge/Hugging_Face-shareRUA-f59e0b?style=for-the-badge&logo=huggingface" alt="Hugging Face shareRUA"></a>
  <a href="https://github.com/starVLA/starVLA/tree/main/starRUA"><img src="https://img.shields.io/badge/Reference_Trainer-StarRUA-059669?style=for-the-badge" alt="Reference trainer: StarRUA"></a>
  <a href="https://starvla.github.io/blogs/starRoboEval/"><img src="https://img.shields.io/badge/Scene_Reference-starRoboEval-7c3aed?style=for-the-badge" alt="Scene Reference starRoboEval"></a>
</p>

---

We believe rich and diverse Robot-Use Agent (RUA) interaction trajectories are vital data for training general embodied intelligence. Yet vast numbers of evaluation rollouts, RL rollouts, teleoperation demonstrations, and interaction logs produced while researching RoboHarness, RoboRSI, and RUA sit unused on lab drives after experiments end.

**ShareRUA** pools multi-turn simulation and real-robot trajectories into an open shared commons. Clone this repository, let your preferred **Code Agent** align the physical contract, pass deterministic validation, inspect an offline **`review.html`** viewer, publish under **your own Hugging Face namespace**, and register via a lightweight GitHub PR.

## Contributor Incentives & Report Co-Authorship

Every valid, merged trajectory contribution (new rollouts/demos, public dataset normalization, grounded keyframe CoT augmentation, or accepted quality replacement) receives full community recognition:
- **Public Contributors Wall**: Featured on the ShareRUA homepage with your name, affiliation, GitHub/HF links, contribution types, and verified trajectory volume.
- **Full HF Ownership + Official Collection**: Publish under **your own Hugging Face user or organization** (keeping all downloads and citations); verified datasets are collected into official **[Hugging Face `shareRUA`](https://huggingface.co/shareRUA)** Collections.
- **Technical Report Co-Authorship**: When the community publishes the **ShareRUA Technical Report**, **all valid contributors are invited as co-authors** (tracked via `submission.json -> contributors`).

---

## Contribute Trajectories in 4 Steps (Code Agent First)

### 1. Clone & Quick Smoke Test (Zero Mandatory Dependencies)

The core `sharerua` CLI runs with Python 3.9+ standard library directly from the repository root (optional `Pillow` shrinks embedded JPEG previews in `review.html`, and `huggingface_hub` provides `hf upload`):

```bash
git clone https://github.com/shareRUA/shareRUA.git
cd shareRUA

# Optional: install CLI + preview/HF helpers (core CLI works even without pip install)
pip install -e ".[all]"

# 5-second smoke test on the built-in 2-episode example
python3 -m sharerua validate examples/minimal_cup_place --no-write
python3 -m sharerua build-review examples/minimal_cup_place
```

### 2. Launch Your Code Agent in `shareRUA/`

`AGENTS.md`, `CLAUDE.md`, and modular [`skills/`](skills/) are built right into the repository. Open any Code Agent in `shareRUA/` and prompt:

> *"Read `AGENTS.md`, `spec/rollout_schema.md`, and `spec/wave1_collection_guide.md`. Convert my dataset at `/path/to/my_raw_data` into `workspace/<slug>/` for benchmark `<benchmark_id>`. Confirm `contract.json` and `submission.json` with me first, then convert, pass `python3 -m sharerua validate`, and build `review.html`."*

Two source tracks are supported (see [`spec/rollout_schema.md`](spec/rollout_schema.md)):
- **Closed-Loop Rollouts (`native_agentic`)**: Online policy/agent interaction logs from simulation harnesses, RL rollouts, or tool-calling/code-execution traces preserving decision-time observations, `<think>` reasoning, actions, and environment feedback.
- **Offline Demonstrations (`offline_demo_converted`)**: Teleoperation or human/scripted demonstrations (LeRobot v2.1/v3.0, HDF5, RLDS, custom folders) converted into observation-to-action turns or sparse manipulation keyframes with optional grounded `<think>` rationales (`skills/keyframe-rationale/SKILL.md`), strictly free of ground-truth leakage.

### 3. Validate & Visually Audit `review.html`

```bash
python3 -m sharerua validate workspace/<slug>
python3 -m sharerua build-review workspace/<slug> --max-episodes 5
```

Open `workspace/<slug>/review.html` in any browser and verify:
- Multi-camera images match `contract.json` camera order and align with state timestamps.
- Badges show the right `train`/`eval` split, `outcome_tier`, `layout_id`, and declared action space.
- Left panel (**`USER` · Policy Input**) contains only decision-time observations/state (no leaked GT actions or future flags).
- Right panel (**`ASSISTANT` · Supervised Output**) shows `<think>` rationale (if present) and accurate structured actions.

### 4. Open-Source on Your Hugging Face & Open a Lightweight PR

```bash
# 1. Stage lightweight JSON receipts in contributions/<slug>/, build HF README.md, review.html.zip & PR_DESCRIPTION.md, and run pre-PR audit
python3 -m sharerua pack-submission workspace/<slug>

# 2. Log in to Hugging Face (once) and upload the full dataset under YOUR user/org namespace
hf auth login
hf repo create <your-hf-org>/<dataset-name> --repo-type dataset --exist-ok
hf upload <your-hf-org>/<dataset-name> workspace/<slug> --repo-type dataset
```
*(If you use an older `huggingface_hub` version, replace `hf` with `huggingface-cli`.)*

Then commit **only `contributions/<slug>/`** (`submission.json`, `contract.json`, `validation_report.json`, and optional `converter.py`, total <= 1 MiB, **zero `.html` or `.zip` files**), paste `workspace/<slug>/PR_DESCRIPTION.md` into your Pull Request, and **drag & drop `workspace/<slug>/review.html.zip` into the PR description/comment**:
- **Agent-Assisted PR Review**: Maintainers and GitHub Actions run `python3 -m sharerua audit-pr contributions/<slug> --verify-hf --markdown` plus [`skills/review-pr/SKILL.md`](skills/review-pr/SKILL.md) to verify your HF dataset's `rollouts.jsonl` SHA256, physical contract, split hygiene, Wave-1 lane coexistence, and `review.html` frames.
- **Automatic Website & Collection Sync**: Merging the PR triggers GitHub Pages to fetch `review.html` from your HF repo during site build (never committed to Git) and update the live ShareRUA Hub, and maintainers add your repo to the **[`huggingface.co/shareRUA` Collection](https://huggingface.co/shareRUA)**.

---

## Collection Policies at a Glance

See [`spec/wave1_collection_guide.md`](spec/wave1_collection_guide.md) and [`spec/rollout_schema.md`](spec/rollout_schema.md) for full details:
- **Wave-1 Scale & Per-Layout Diversity**: Wave 1 targets ~50 curated contributor lanes overall with per-benchmark caps in [`registry/wishlist.json`](registry/wishlist.json). Within a single `(rollout_method x cot_pattern)` lane, submit at most **10 trajectories per layout** for simulation benchmarks (and up to **20 per physical setup** for real robots).
- **Non-Conflicting Parallel Contributions**: Multiple contributors can contribute to the same benchmark without conflict whenever they use a distinct `rollout_method` or `cot_pattern` (or real-robot `outcome_tier`); each lane gets its own independent quota.
- **Train vs. Eval Split Separation**: Official evaluation / holdout splits (such as `LIBERO-Plus`, `libero_10`, `VLN-CE val_unseen`, `RoboUniverse-Verified`) are **also welcome for collection**: explicitly separate them via `dataset_split: "eval"` (`training_eligible: false`) or per-episode `meta.split` so `train` splits stay uncontaminated.
- **Real-Robot Priority & Two-Tier Separation**: Real-robot tracks have higher Wave-1 demand and welcome both **verified task-success trajectories** (`outcome_tier: "success_complete"`, `meta.success: true`) and **goal-directed partial-progress trajectories** (`outcome_tier: "goal_directed_partial"`, `meta.success: false`), strictly separated so they are never mixed unlabeled.
- **Physically Grounded Action Spaces Recommended (Custom Allowed)**: We recommend physically meaningful action spaces first (`delta EEF pose`, `absolute EEF pose`, or physical joint/body/skeleton poses with explicit frames and `m`/`rad` units). Wishlist action spaces are reference examples only; declare your actual action space truthfully in `contract.json`, and it will display automatically on your dataset card upon PR merge.
- **Quality Replacements (`replacement_dataset`)**: If you find a contract, CoT, or split defect in an existing dataset, submit a replacement PR with `contribution_type: "replacement_dataset"` + `supersedes` (see [`skills/review-pr/SKILL.md`](skills/review-pr/SKILL.md)). Original HF repos and authorship stay intact.

---

## Repository Structure

```text
shareRUA/
├── AGENTS.md / CLAUDE.md         # End-to-end instructions for any Code Agent
├── README.md                     # Contributor guide & repository overview
├── skills/                       # Modular step-by-step agent skills
│   ├── inspect-contract/         # 1. Probe source, scaffold workspace & lock contract.json
│   ├── convert-rollouts/         # 2. Convert rollouts or demos to rollouts.jsonl + frames/
│   ├── keyframe-rationale/       # 3. Optional sparse manipulation keyframes & grounded CoT
│   └── review-pr/                # 4. Maintainer agent workflow for auditing incoming PRs
├── spec/                         # Formal schemas & collection guides
│   ├── rollout_schema.md         # Multi-turn dialogue format, physical contract & anti-leakage rules
│   ├── wave1_collection_guide.md # Wave-1 quotas, coexistence, real-robot tiers & train/eval split rules
│   ├── contract.schema.json      # Physical observation & action contract schema
│   └── submission.schema.json    # Dataset PR metadata schema
├── sharerua/                     # Zero-mandatory-dependency Python CLI
│   ├── cli.py                    # `validate`, `build-review`, `pack-submission`, `audit-pr`, `build-site`
│   ├── validate.py               # Deterministic format, anti-leakage, split & tier validator
│   ├── review_builder.py         # Standalone offline review.html generator
│   ├── packer.py                 # HF Dataset Card, review.html.zip, PR_DESCRIPTION.md & PR staging
│   ├── audit_pr.py               # PR hygiene, Wave-1 coexistence & remote HF SHA256 auditor
│   └── site_builder.py           # Static portal catalog generator
├── registry/
│   └── wishlist.json             # 20 tracked simulation & real-robot benchmarks (open to custom_<name>)
├── contributions/                # Lightweight PR receipts (JSON + optional converter.py; NO .html)
├── examples/
│   └── minimal_cup_place/        # Self-contained 2-episode example ready to validate & preview
├── tests/                        # Zero-dependency unittest regression suite
├── .github/                      # CI guardrails, Pages deployment & PR template
└── docs/                         # Interactive ShareRUA Community Web Hub (GitHub Pages)
```

---

## License

Released under the [MIT License](LICENSE) as part of the [StarVLA](https://github.com/starVLA/starVLA) open-source robotics ecosystem. Individual contributed datasets carry their respective licenses declared in `submission.json`.
