<h1 align="center">ShareRUA: Open Robot-Use Agent Trajectory Hub</h1>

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

**ShareRUA** is an open community hub, trajectory wishlist, and AI-assisted conversion pipeline for collecting and sharing multi-turn robot &amp; embodied-agent trajectories.

Whether your trajectories come from any robot harness or RUA workflow—**evaluation rollouts, RL rollouts**, teleoperation/scripted demonstrations, or curated public datasets (LeRobot v2.1/v3.0, HDF5, RLDS, custom logs)—clone **ShareRUA** and let **Claude Code** or **Codex** standardize them into clean multi-turn `rollouts.jsonl` datasets, guarded by deterministic validation and an offline interactive **`review.html`** viewer.

## 🏆 Contributor Incentives & Report Co-Authorship

Every valid, merged trajectory contribution (new rollouts/demos, public dataset normalization, or grounded keyframe CoT augmentation) receives full community recognition:
- **Public Contributors Wall**: Featured on the ShareRUA homepage with your name, affiliation, GitHub/HF links, contribution types, and verified trajectory volume.
- **Full HF Ownership + Official Collection**: Publish under **your own Hugging Face user/organization** (keeping full downloads and citations), while verified datasets are collected into official **[Hugging Face `shareRUA`](https://huggingface.co/shareRUA)** Collections.
- **Technical Report Co-Authorship**: When the community publishes the **ShareRUA Technical Report**, **all valid contributors are invited as co-authors** (tracked via `submission.json -> contributors`).

---

## 🌐 Community Data Hub & Trajectory Wishlist

Open **[`docs/index.html`](docs/index.html)** locally (or visit **[sharerua.github.io](https://sharerua.github.io/)**) to explore:

0. **📊 Data Dashboard**:
   - Interactive visual dashboard powered by `submission.json -> dataset_meta` (written by your Codex/Claude agent) and automated `sharerua validate` statistics—tracking KPIs, data origin & track breakdowns, scene coverage progress, turn-length histograms, cumulative growth, and embodiment diversity.
1. **🎯 RUA / VLA Data Wishlist (All Benchmarks & Environments Welcome)**:
   - Highlights common simulation benchmarks (`LIBERO`, `RoboCasa365`, `RoboTwin 2.0`, `RoboLab`, `RoboWild`, `RoboUniverse-10K`, `SimplerEnv`, `CALVIN`, `BEHAVIOR-1K`, `RoboDojo`, `VLA-Arena`, `DOMINO`, `VLN-CE`, etc.) and real-robot tracks (`Franka`, `ALOHA/AgileX`, `Unitree G1 / UMI / SO-101`), along with evaluation holdout rules.
   - **Not limited to our list**: any new simulation benchmark, custom harness, or real-robot setup is welcome—use `custom_<name>` or propose new scenes via PR!
   - Click **"Claude/Codex Prompt"** on any card to copy a ready-to-run conversion prompt.
2. **📦 Contributed Datasets & Interactive `review.html` Previews**:
   - Browse community-submitted trajectory datasets, inspect their `contract.json` physical semantics, preview actual multi-camera turns in `review.html`, and see the **Contributors Wall**.
3. **🧪 Client-Side `rollouts.jsonl` Quick Checker**:
   - Drag and drop any local `rollouts.jsonl` file in the browser to verify message roles, `supervise` indices, and anti-leakage rules without uploading data.

---

## 🚀 Contribute Trajectories in 4 Steps (Claude Code / Codex First)

### 1. Clone & Install Guardrail CLI

```bash
git clone https://github.com/shareRUA/shareRUA.git
cd shareRUA
pip install -e .

# Optional: 5-second smoke test on the built-in 2-episode example
python3 -m sharerua validate examples/minimal_cup_place
python3 -m sharerua build-review examples/minimal_cup_place
```

### 2. Launch Claude Code or Codex in `shareRUA/`

`AGENTS.md`, `CLAUDE.md`, and modular [`skills/`](skills/) are built right into the repository. Launch `claude` or `codex` and prompt:

> *"Read `AGENTS.md`. Convert my dataset at `/path/to/my_raw_data` into ShareRUA format for benchmark `<benchmark_id>`. First inspect the raw metadata and confirm `contract.json` with me, then convert, pass `python3 -m sharerua validate`, and generate `review.html`."*

Two source tracks are supported (see [`spec/rollout_schema.md`](spec/rollout_schema.md)):
- **Track A (`native_agentic`)**: Closed-loop policy/agent interaction logs collected in simulation environments (e.g., via `starRoboEval` services), RL rollouts, or tool-calling traces preserving decision-time observations, `<think>` reasoning, actions, and environment feedback.
- **Track B (`offline_demo_converted`)**: Human/scripted demonstrations or teleoperation converted into observation-to-action turns or sparse manipulation keyframes with grounded English `<think>` rationales (`skills/keyframe-rationale/SKILL.md`), strictly free of ground-truth leakage.

### 3. Visually Audit `review.html`

Open `<your_output_dir>/review.html` in any browser. Verify:
- Multi-camera images match `contract.json` camera order and align with state timestamps.
- Left panel (**`USER` · Policy Input**) contains only decision-time observations/state (no leaked GT actions or future flags).
- Right panel (**`ASSISTANT` · Supervised Output**) shows `<think>` rationale (if applicable) and accurate structured action JSON.

### 4. Open-Source on Your Hugging Face & Submit a Lightweight PR

Contributors keep full ownership and credit by publishing the dataset **under their own Hugging Face user or organization namespace**, after which maintainers review the PR and collect verified datasets into the official **[Hugging Face `shareRUA` Collections](https://huggingface.co/shareRUA)**:

```bash
# 1. Stage lightweight JSON receipts into contributions/<slug>/ and build HF README.md + review.html.zip
python3 -m sharerua pack-submission /path/to/your_converted_dataset

# 2. Open-source full rollouts.jsonl + frames/ + review.html under YOUR Hugging Face user/org
hf upload <your-hf-org-or-username>/<dataset-name> /path/to/your_converted_dataset --repo-type dataset
```

Then commit **only `contributions/<slug>/`** (`submission.json`, `contract.json`, `validation_report.json`, and optional `converter.py` — **≤ 1 MiB, never commit `review.html`**) and open a Pull Request, **dragging & dropping `review.html.zip` into the PR description/comment** (GitHub PR comments support `.zip` attachments, keeping the Git repo lean):
- **Agent-Assisted PR Review**: Maintainers (and GitHub Actions) run `python3 -m sharerua audit-pr contributions/<slug> --verify-hf --markdown` (or `--review-html <unzipped_path>`) plus [`skills/review-pr/SKILL.md`](skills/review-pr/SKILL.md) to verify your HF dataset's `rollouts.jsonl` SHA256, physical contract, holdout split, and `review.html` frames.
- **Automatic Website & Collection Sync**: Merging the PR triggers GitHub Pages to fetch `review.html` from your HF repo during site build (never committed to Git) and update the live ShareRUA Hub, and maintainers add your repo to the **[`huggingface.co/shareRUA` Collection](https://huggingface.co/shareRUA)**.

### Wave-1 Quota & Multi-Method / Multi-CoT Coexistence

To maximize trajectory diversity while keeping Wave 1 focused and high-signal:
- **Wave-1 Campaign Scale**: ~50 curated contributor submissions/teams overall, with per-benchmark episode caps listed in [`registry/wishlist.json`](registry/wishlist.json).
- **Per-Layout Cap (`<= 10 trajectories / layout`)**: Within a single `(rollout_method x cot_pattern)` lane, submit at most **10 trajectories per layout** (`meta.layout_id` / `initial_state_id` / `seed`). `sharerua validate` automatically computes `unique_layouts`, `max_episodes_per_layout`, and `layouts_over_cap`.
- **Non-Conflicting Parallel Contributions**: Multiple contributors can contribute to the same benchmark (e.g., `libero`, `robocasa365`, `robodojo`) without conflict whenever they use a distinct rollout method or CoT pattern (`dataset_meta.rollout_method` + `dataset_meta.cot_pattern`). Each distinct lane recalculates its own `<= 10 / layout` quota independently up to the benchmark's Wave-1 cap.
- **Real-Robot Priority & Two-Tier Separation**: Real-robot tracks carry higher Wave-1 demand with more flexible setup rules, welcoming both **verified task-success trajectories** (`outcome_tier: "success_complete"`) and **goal-directed partial-progress trajectories** (`outcome_tier: "goal_directed_partial"`), strictly separated so they are never mixed unlabeled.
- **Train vs. Eval Split Separation**: Evaluation / holdout benchmarks and splits (such as `LIBERO-Plus`, `libero_10`, `VLN-CE val_unseen`, or official eval seeds) are **also welcome for collection**: simply separate them explicitly into the `eval` split (`dataset_split: "eval"`, `training_eligible: false`, or per-episode `meta.split`) so training sets stay uncontaminated.
- **Physically Grounded Action Spaces Recommended (Custom Allowed)**: We recommend physically meaningful action spaces first (such as `delta EEF pose`, `EEF pose`, or physical joint/skeleton poses with explicit coordinate frames and `m`/`rad` units). Action spaces shown in the Wishlist are reference examples only; declare your actual action space in `contract.json` and it will render on your dataset card upon PR merge.
- See [`spec/wave1_collection_guide.md`](spec/wave1_collection_guide.md) for the complete benchmark layout table, lane-signature matching rules, and per-benchmark Wave-1 caps.

### Updating or Replacing an Existing Contribution (`replacement_dataset`)

If you spot a physical contract error, CoT grounding issue, or evaluation holdout leak in an existing contribution and have a higher-quality conversion, you can submit a replacement PR:
- Set `"contribution_type": "replacement_dataset"` and include a `"supersedes"` block referencing the target slug in `submission.json` (see [`spec/submission.schema.json`](spec/submission.schema.json) and [`skills/review-pr/SKILL.md`](skills/review-pr/SKILL.md)).
- The original contributor's Hugging Face repository and authorship credit remain intact; whether to mark the older entry as superseded is decided by maintainers after an open three-party PR discussion.

---

## 📁 Repository Structure

```text
shareRUA/
├── AGENTS.md / CLAUDE.md         # End-to-end instructions for Codex & Claude Code
├── skills/                       # Step-by-step agent skills
│   ├── inspect-contract/         # 1. Inspect raw dataset & confirm contract.json + holdouts
│   ├── convert-rollouts/         # 2. Convert native rollouts or demos to RUA trajectory rollouts.jsonl
│   └── keyframe-rationale/       # 3. Optional sparse manipulation keyframe selection & grounded CoT
├── spec/                         # Formal schemas & rollout specification
│   ├── rollout_schema.md         # RUA trajectory dialogue format, precision & anti-leakage rules
│   ├── wave1_collection_guide.md # Wave-1 quotas, <=10/layout diversity rule & parallel Method x CoT coexistence
│   ├── contract.schema.json      # Physical observation & action contract schema
│   └── submission.schema.json    # Dataset PR metadata schema
├── sharerua/                     # Deterministic Python CLI (`validate`, `build-review`, `pack-submission`, `audit-pr`, `build-site`)
├── registry/
│   └── wishlist.json             # Potential RUA data sources (simulation environments + real-robot tracks)
├── contributions/                # Lightweight PR registry (submission.json + contract.json + validation_report.json; NO .html)
├── examples/
│   └── minimal_cup_place/        # Self-contained 2-episode example ready to validate & preview
└── docs/                         # Interactive ShareRUA Community Web Hub (GitHub Pages)
```

---

## 📜 License

Released under the [MIT License](LICENSE) as part of the [StarVLA](https://github.com/starVLA/starVLA) open-source robotics ecosystem. Individual contributed datasets carry their respective licenses declared in `submission.json`.
