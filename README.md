<h1 align="center">ShareRUA: Open Robot-Use Data Hub</h1>

<p align="center">
  <b>Open community hub and Code-Agent-guided toolkit for sharing multi-turn robot &amp; embodied-agent trajectories</b>
</p>

<p align="center">
  <a href="https://rua-index.github.io/ShareRUA/"><img src="https://img.shields.io/badge/Community_Hub-rua--index.github.io/ShareRUA-2563eb?style=for-the-badge" alt="Community Hub"></a>
  <a href="https://huggingface.co/shareRUA"><img src="https://img.shields.io/badge/Hugging_Face-shareRUA-f59e0b?style=for-the-badge&logo=huggingface" alt="Hugging Face shareRUA"></a>
  <a href="https://github.com/starVLA/starVLA/tree/main/starRUA"><img src="https://img.shields.io/badge/Reference_Trainer-StarRUA-059669?style=for-the-badge" alt="Reference trainer: StarRUA"></a>
  <a href="https://starvla.github.io/blogs/starRoboEval/"><img src="https://img.shields.io/badge/Scene_Reference-starRoboEval-7c3aed?style=for-the-badge" alt="Scene Reference starRoboEval"></a>
</p>

---

We believe rich and diverse Robot-Use Agent (RUA) interaction trajectories are vital data for training general embodied intelligence. Yet the many evaluation runs, RL rollouts, teleoperation demonstrations, and interaction trajectories produced while researching Agentic Robots, building RoboHarness, exploring RoboRSI, and letting frontier LLMs drive robots often sit on lab hard drives once experiments end, rarely reused across platforms.

**ShareRUA** hopes to pool these multi-turn simulation and real-robot trajectories into an open, shared data pool. Contributors keep full open-source ownership under **their own Hugging Face namespace**, while unified specs, deterministic validation, an offline `<dataset-name>.html` viewer, and open community discussion let every trajectory be tested in real training and evaluation, building genuinely usable open-source robot interaction data together with the community.

## Two Parts of This Repository

This repo serves two distinct roles so contributors never have to wade through website internals:

| Part | Directories | Who Uses It |
| --- | --- | --- |
| **1. Data-Sharing Kit (`datakit/`)** | `AGENTS.md`, `datakit/` (`scripts/`, `docs/`, `skills/`, `examples/`), `workspace/` (local) -> `contributions/<slug>/` | **Contributors & Code Agents**: convert, validate, visually inspect, and submit trajectory datasets. |
| **2. Community Portal & CI (`portal/`)** | `portal/` (`site/`, `registry/`, `scripts/`, `org-home/`, `tests/`), `.github/` | **Maintainers & GitHub Actions**: powers `rua-index.github.io/ShareRUA` and automated PR verification. **Do not edit `portal/` in data PRs.** |

## Contributor Incentives & Report Co-Authorship

Every valid, merged trajectory contribution (new rollouts/demos, public dataset normalization, grounded keyframe CoT augmentation, or accepted quality replacement) receives full community recognition:
- **Public Contributors Wall**: Featured on the ShareRUA homepage with your name, affiliation, GitHub/HF links, contribution types, and verified trajectory volume.
- **Full HF Ownership + Official Collection**: Publish under **your own Hugging Face user or organization** (keeping all downloads and citations); verified datasets are collected into official **[Hugging Face `shareRUA`](https://huggingface.co/shareRUA)** Collections.
- **Technical Report Co-Authorship**: Contributors of merged reusable trajectory datasets co-author the **ShareRUA Technical Report** (tracked via `submission.json -> contributors`). Listings and ordering reflect originality, real-robot and scene diversity, reasoning depth, and ready-to-use packaging; see [`datakit/docs/credit-and-ranking.md`](datakit/docs/credit-and-ranking.md).

---

## Contribute Trajectories (Two Ways)

First, clone the repo (core validation & review scripts run on Python 3.9+ stdlib; install `pip install Pillow pyarrow huggingface_hub` to pack Hugging Face native Parquet shards with zero loose image files, downscale preview frames, and use the `hf` upload CLI):

```bash
git clone https://github.com/rua-index/ShareRUA.git
cd ShareRUA
```

### Path A (Recommended): Guided Code Agent Concierge

Open `ShareRUA/` in **any Code Agent** (Claude Code, Codex, Cursor, GitHub Copilot, Gemini CLI, etc.; they all pick up `AGENTS.md` automatically) and simply say:

> **"Help me share my robot dataset."** *(or in Chinese: **「帮我分享一份机器人轨迹数据」**)*

The agent automatically enters **ShareRUA Guided Share Concierge** mode ([`datakit/skills/share-concierge/SKILL.md`](datakit/skills/share-concierge/SKILL.md)) and guides you step by step:
1. **Light Intake & Auto-Probe**: Asks 2-3 simple questions (raw path, scene/method, split/tier), inspects your raw files and sample frames itself, and checks `portal/registry/benchmarks/` + existing `contributions/`.
2. **Human-Readable Confirmation Card**: Summarizes cameras, physical action space/units/gripper sign, `train`/`eval` split, and author attribution for a quick yes/edit check before writing conversion code.
3. **2-3 Episode Visual Check First**: Converts a 2-3 episode sample, passes `datakit/scripts/validate.py`, builds `<dataset-name>.html`, and walks you through a 30-second visual sanity check before bulk conversion.
4. **Full Conversion & `validate PASS`**: Converts the full dataset respecting per-layout diversity caps and verifies zero leakage.
5. **Upload to Your HF & Lightweight PR**: Runs `datakit/scripts/pack_submission.py`, checks remote HF SHA256 after you upload, and prepares `contributions/<slug>/` + a PR description with the preview link.

*(If you stop halfway and reopen the session later, the concierge detects existing progress under `workspace/<slug>/` and resumes cleanly.)*

### Path B: Self-Serve Manual Workflow (No Agent Needed)

If you prefer writing your own converter directly:

1. **Smoke-test the built-in 2-episode example** (`datakit/examples/minimal_cup_place/`):
   ```bash
   python3 datakit/scripts/validate.py datakit/examples/minimal_cup_place --no-write
   python3 datakit/scripts/build_review.py datakit/examples/minimal_cup_place
   ```
2. **Read [`datakit/docs/data-format.md`](datakit/docs/data-format.md) and [`datakit/docs/physical-contract.md`](datakit/docs/physical-contract.md)** and export your local staging dataset into `workspace/<slug>/staging/` (`rollouts.jsonl`, `frames/`, `contract.json`, `submission.json`).
3. **Validate & visually audit `<dataset-name>.html`**:
   ```bash
   python3 datakit/scripts/validate.py workspace/<slug>
   python3 datakit/scripts/build_review.py workspace/<slug> --max-episodes 5
   ```
   Open `workspace/<slug>/staging/<dataset-name>.html` in your browser to verify synchronized camera order, zero leakage in the `USER` panel, and accurate actions in the `ASSISTANT` panel. For relabeled or converted **simulation** demonstrations, running a **simulation replay check** (re-executing exported `assistant` actions in the source simulator from the matching initial state and recording the pass rate in `dataset_meta.notes`) is strongly recommended; see [`datakit/docs/physical-contract.md`](datakit/docs/physical-contract.md#4-simulation-replay-verification-strongly-recommended-for-relabeled-sim-data).
4. **Pack into Hugging Face Parquet shards, upload to your own Hugging Face, and open a lightweight PR**:
   ```bash
   # Pack staging/ into workspace/<slug>/hf_dataset/data/*.parquet (~256 MiB/shard, zero loose frames/),
   # build HF README.md, <dataset-name>.html, PR_DESCRIPTION.md & stage JSON receipts in contributions/<slug>/
   python3 datakit/scripts/pack_submission.py workspace/<slug> --format parquet

   # Upload the pure Parquet dataset folder (data/*.parquet, <dataset-name>.html, README.md, JSON metadata) to YOUR HF namespace
   hf auth login
   hf repo create <your-hf-org>/<dataset-name> --repo-type dataset --exist-ok
   hf upload <your-hf-org>/<dataset-name> workspace/<slug>/hf_dataset --repo-type dataset
   ```
   *(On older `huggingface_hub` versions, replace `hf` with `huggingface-cli`.)*

   Commit **only `contributions/<slug>/`**, paste `workspace/<slug>/pr_attachments/PR_DESCRIPTION.md` into your PR with the HTML preview link. ShareRUA recommends **Parquet Standard** (`data/*.parquet`), also accepts **JSONL Compatible** (`--format legacy_jsonl`), and supports zero-reupload **Custom + Adapter** indexing (`--format custom_adapter` with `contract.json`, `converter.py`, and a 3-5 episode verified sample preview) for contributors who already host a custom Hugging Face repo. See [`datakit/docs/submission.md`](datakit/docs/submission.md#2-format-tiers--what-goes-where).

---

## Data Format at a Glance (`rollouts.jsonl`)

ShareRUA stores each episode as one line in `rollouts.jsonl` using a standard **multi-turn multimodal chat JSONL** structure (`system` / `user` / `assistant`), directly compatible with VLM SFT / RL loaders (e.g. StarRUA's `AgenticRolloutDataset`):

```json
{
  "uid": "libero_goal_ep0001",
  "messages": [
    {"role": "system", "content": "Task: put the bowl on the stove.\nAction protocol: Output optional <think>...</think> followed by a JSON action in base frame."},
    {"role": "user", "content": [
      {"type": "image", "image": "frames/ep0001/t00_agentview.jpg"},
      {"type": "image", "image": "frames/ep0001/t00_wrist.jpg"},
      {"type": "text", "text": "Step 0 (0.00s)\nCamera order: [agentview, wrist]\nState: {\"eef_pos_m\": [0.0125, -0.184, 0.241], \"gripper_open\": 1.0}"}
    ]},
    {"role": "assistant", "content": "<think>Move above the bowl rim before descending.</think>\n{\"eef_delta_m\": [0.045, 0.032, -0.02], \"eef_rot_axis_angle_rad\": [0.0, 0.0, 0.0], \"gripper_cmd\": 1.0}"},
    {"role": "user", "content": [
      {"type": "image", "image": "frames/ep0001/t01_agentview.jpg"},
      {"type": "image", "image": "frames/ep0001/t01_wrist.jpg"},
      {"type": "text", "text": "Step 1 (0.50s)\nCamera order: [agentview, wrist]\nState: {\"eef_pos_m\": [0.0575, -0.152, 0.221], \"gripper_open\": 1.0}"}
    ]},
    {"role": "assistant", "content": "<think>Aligned over the bowl rim; close the gripper to grasp.</think>\n{\"eef_delta_m\": [0.0, 0.0, -0.03], \"eef_rot_axis_angle_rad\": [0.0, 0.0, 0.0], \"gripper_cmd\": -1.0}"}
  ],
  "supervise": [2, 4],
  "meta": {"episode_id": "ep0001", "benchmark": "libero", "suite_or_task": "libero_goal/put_the_bowl_on_the_stove", "layout_id": "init_state_12", "split": "train", "success": true}
}
```

Full field constraints, variants (real-robot two-tier & tool-calling/code-execution traces), and anti-leakage rules live in [`datakit/docs/data-format.md`](datakit/docs/data-format.md).

---

## Documentation

Every rule is written once, in [`datakit/docs/`](datakit/docs/README.md):

| Document | Covers |
| --- | --- |
| [data-format.md](datakit/docs/data-format.md) | `rollouts.jsonl` format, anti-leakage rule, numeric precision, turn granularity, `<dataset-name>.html` |
| [physical-contract.md](datakit/docs/physical-contract.md) | `contract.json`, verifying physical semantics, action space recommendation |
| [collection-policy.md](datakit/docs/collection-policy.md) | Wave-1 scale, lanes and coexistence, per-layout caps, train/eval splits, real-robot outcome tiers |
| [submission.md](datakit/docs/submission.md) | `submission.json`, Hugging Face vs Git, PR review, replacements |
| [credit-and-ranking.md](datakit/docs/credit-and-ranking.md) | Transparent contribution ranking, per-scene cold-start pioneer weight, and Technical Report co-authorship |
| [portal/registry/](portal/registry/README.md) | Tracked benchmarks, one file each; how to propose a new one |

---

## Preview the portal in the contribution repository

Contributors and reviewers work in `rua-index/ShareRUA`. After running `datakit/scripts/pack_submission.py`, start the portal from the repository root to inspect your dataset card and locally generated trajectory preview:

```bash
python3 portal/scripts/build_site.py
python3 -m http.server 8766 --bind 127.0.0.1 --directory portal/site
```

Open <http://127.0.0.1:8766/#explore>. To see the published dataset previews after a PR has merged, update your local `main` and build with `python3 portal/scripts/build_site.py --fetch-reviews` before serving the same directory.

**Homepage leaderboards.** Run `python3 portal/scripts/build_site.py --fetch-impact` to include public Hugging Face downloads and likes in the local catalog. Without the flag the build remains offline and the homepage shows recent submissions. The scheduled Pages build refreshes counters daily at 03:23 UTC and caches 15 UTC dates in `workspace/.impact/history.json`. Cache eviction restarts the observation window.

- Trending ranks by the difference in cumulative downloads seven days apart. Until history is available, the page labels and uses HF's rolling 30-day count. Daily charts require seven consecutive differences. A rising star needs at least 20 downloads in seven days and twice the nonzero prior week. The 1K badge uses lifetime downloads.
- Missing metrics display as a dash. Coverage counts datasets with a public 30-day counter. Each contributor or organization gets the full count of each distinct associated repository once. Collaborators can share data, so do not sum leaderboard rows. These counters reflect repository traffic, not unique users or confirmed training runs. They never change the contribution score or authorship.
- The homepage lists contributor affiliations as supplied. Initials are for identification and imply no institutional endorsement.

**To preview an open PR**, open its Actions run in the contribution repository and download the `portal-preview` artifact. GitHub builds it from the proposed merge with the base branch. PR and manual runs offer this optional download for one day after a successful audit. Push and scheduled builds skip this ZIP. If it expires or upload fails, use the local build below. Extract the ZIP, open a terminal in the directory containing `index.html`, and run:

```bash
python3 -m http.server 8766 --bind 127.0.0.1
```

Open the same local URL. This serves the built portal, including its catalog and available trajectory viewers, with no publishing credentials or second repository checkout.

You can also build the proposed merge locally, including before CI finishes. From your `rua-index/ShareRUA` clone, set the PR number and run:

```bash
pr_number=123  # replace with the open PR number
git fetch https://github.com/rua-index/ShareRUA.git "refs/pull/$pr_number/merge" &&
  git worktree add --detach "../ShareRUA-pr-$pr_number" FETCH_HEAD &&
  cd "../ShareRUA-pr-$pr_number" &&
  python3 portal/scripts/build_site.py --fetch-reviews &&
  python3 -m http.server 8767 --bind 127.0.0.1 --directory portal/site
```

Visit <http://127.0.0.1:8767/#explore>. The worktree leaves your contribution checkout in place. If a PR has merge conflicts, resolve them first so GitHub can generate the merge ref.

### Private Hugging Face preview

Set the GitHub Actions secret `HF_WRITE_TOKEN` to a fine-grained Hugging Face token with read and write access only to `shareRUA/portal-preview`. Keep the existing dataset read secret separate. The portal workflow syncs the audited site on pushes to main, at 03:23 UTC daily, and on **Run workflow** with main selected. Pull requests never run the sync. Remove the write secret to pause it.

The sync updates the private static Space in one commit and preserves unrelated files, including the Space README. A concurrent update rejects the commit. Inspect the latest Space revision before retrying. For a read-only comparison, install `huggingface_hub`, build with `--fetch-reviews --fetch-impact` and run `python3 portal/scripts/deploy_hf_space.py --dry-run` with read access to the Space.

### Public website

Website code, contribution PRs, and portal deployments belong to `rua-index/ShareRUA`. When ready to publish, select **GitHub Actions** in this repository's Pages settings and set its Actions variable `PORTAL_PUBLISH_ENABLED` to `true`. Successful `main` builds then deploy `portal/site/` to `https://rua-index.github.io/ShareRUA/`.

The organization homepage has one job. Publish [portal/org-home/index.html](portal/org-home/index.html) once as the root `index.html` of the Pages site for `rua-index/rua-index.github.io` (and/or `ShareRUA/sharerua.github.io`). It sends visitors straight to `https://rua-index.github.io/ShareRUA/#explore`. Later portal updates are recorded and deployed in the contribution repository.

---

## Repository Structure

```text
ShareRUA/
├── README.md / AGENTS.md / CLAUDE.md / GEMINI.md / LICENSE
├── .github/                              # CI guardrails, Pages deploy & PR template
├── dev-notes/                            # Internal engineering notes
├── contributions/                        # Lightweight PR receipts (JSON + optional converter.py; NO .html)
├── workspace/                            # Local conversion workspace (.gitignore ignored)
│
├── datakit/                               # Part 1: Data-Sharing Kit (Contributors & Code Agents)
│   ├── scripts/                          #   Python 3.9+ stdlib + optional Pillow/pyarrow scripts
│   │   ├── validate.py                   #     Format, anti-leakage, split, tier & placeholder validator (JSONL & Parquet)
│   │   ├── build_review.py               #     Standalone offline <dataset-name>.html generator
│   │   ├── pack_submission.py            #     Parquet sharding (data/*.parquet), HF README, HTML preview & PR staging
│   │   ├── parquet_io.py                 #     HF-native Parquet shard encoder/decoder (Sequence(Image))
│   │   └── unpack_parquet.py             #     Lossless unpacker from data/*.parquet back to rollouts.jsonl + frames/
│   ├── docs/                             #   Rules, each written once (+ JSON Schemas)
│   │   ├── data-format.md                #     rollouts.jsonl, anti-leakage, precision, granularity
│   │   ├── physical-contract.md          #     contract.json & action space recommendation
│   │   ├── collection-policy.md          #     Lanes, caps, train/eval, real-robot tiers
│   │   ├── submission.md                 #     submission.json, HF vs Git, PR review, replacements
│   │   └── schemas/                      #     rollout, contract & submission JSON Schemas
│   ├── skills/                           #   Agent workflows (steps only; rules link to datakit/docs/)
│   │   ├── share-concierge/              #     Default entry: guided onboarding concierge
│   │   ├── 1-inspect-contract/           #     Probe source, draft contract
│   │   ├── 2-convert-rollouts/           #     Write the converter, avoid common pitfalls
│   │   ├── 3-keyframe-rationale/         #     Optional sparse keyframes & grounded <think>
│   │   ├── 4-setup-hf-repo/              #     First-time Hugging Face account, token & dataset repo setup
│   │   └── maintainer-review-pr/         #     Maintainer PR audit & replacements
│   └── examples/minimal_cup_place/       #   Self-contained 2-episode example ready to validate & preview
│
└── portal/                               # Part 2: Community Portal & CI (Maintainers / GitHub Actions)
    ├── site/                             #   Community Web Hub source (GitHub Pages; data files are generated)
    ├── registry/                         #   Benchmark registry & official certification (verified.json)
    ├── scripts/                          #   audit_pr.py, build_site.py, registry.py
    ├── org-home/                         #   Redirect index.html for rua-index/rua-index.github.io
    └── tests/                            #   Zero-dependency unittest regression suite
```

---

## License

Released under the [MIT License](LICENSE) as part of the [StarVLA](https://github.com/starVLA/starVLA) open-source robotics ecosystem. Individual contributed datasets carry their respective licenses declared in `submission.json`.
