# Collection Policy

This is the single source of truth for what ShareRUA collects and how submissions on the same benchmark coexist: Wave-1 quotas, per-layout diversity, train/eval separation, and real-robot outcome tiers.

Per-benchmark numbers live in [`portal/registry/benchmarks/<id>.json`](../../portal/registry/benchmarks/) and global settings in [`portal/registry/index.json`](../../portal/registry/index.json). Those files drive both CI (`portal/scripts/audit_pr.py`) and the web portal (`portal/scripts/build_site.py`). Maintainers may tune caps as Wave 1 progresses.

---

## 0. Acceptance Criteria and Compliance

Before converting a dataset, verify that it meets ShareRUA's baseline quality and compliance bar:

- **Visual & multi-turn interaction**: Every episode must contain visual observations (at least 1 declared RGB camera) and genuine observation-to-action decision turns.
- **Failure & partial trajectory boundary**:
  - **Simulation**: Accept verified successful trajectories and error-recovery trajectories that detect mistakes and recover toward or reach task completion. Do not submit uninformative random exploration, reset-glitched runs, or unrecovered crashes.
  - **Real robots**: Accept both `success_complete` and `goal_directed_partial` trajectories (strictly separated; see Section 5 below). Exclude random motions, hardware faults, or trajectories without meaningful goal-directed progress.
- **Privacy, consent, and open-source rights (especially real robots)**:
  - Contributors must hold the legal right to open-source the dataset under the license declared in `submission.json` (e.g. `Apache-2.0`, `MIT`, `CC-BY-4.0`) and retain upstream attribution/license terms for public dataset conversions.
  - For real-robot camera frames, avoid capturing identifiable faces, lab ID badges, personal screens, or restricted facility details, or blur/redact them before uploading to Hugging Face.

---

## 1. Wave-1 Scale

- About **50** validated contributor submissions (lanes) overall for the first ShareRUA release and Technical Report.
- Each benchmark declares an episode cap (`target_episodes`) and a lane cap (`wave1_max_lanes`).
- Benchmarks outside the registry are welcome too: set `benchmark_id: "custom_<name>"`.

---

## 2. Lanes and Parallel Coexistence

A benchmark is not a single-winner slot. Each submission occupies a **lane** identified by:

```text
lane = (benchmark_id, data_origin, rollout_method, cot_pattern, outcome_tier)
```

(`rollout_method`, `cot_pattern`, and `outcome_tier` are fields of `submission.json -> dataset_meta`; see [submission.md](submission.md#dataset_meta).)

- **Different lane** on the same benchmark: `PARALLEL_NON_CONFLICTING`. Each lane gets its own independent quota, and all contributors are credited. Example on `libero`: evaluation rollouts with stepwise CoT, RL rollouts with error-recovery branches, teleop demos with keyframe rationales, and code-as-policy traces all coexist.
- **Same lane** as an existing submission: `POTENTIAL_OVERLAP`, reviewed by maintainers:
  - covering disjoint tasks or layouts: accepted as an incremental shard;
  - fixing defects in the existing submission: submit as a replacement (see [submission.md](submission.md#5-replacing-an-existing-submission)).

---

## 3. Per-Layout Diversity Cap

Within one lane, keep at most:
- **10 trajectories per layout** for simulation benchmarks,
- **20 trajectories per physical setup** for real-robot tracks.

Record the layout identifier in each episode's `meta`:

| Benchmark type | `meta` field | Example |
| --- | --- | --- |
| LIBERO / VLA-Arena | `layout_id` or `initial_state_id` | `"init_state_12"` |
| RoboDojo | `layout_id` | `"layout_17"` |
| RoboCasa365 / RoboTwin / DOMINO | `layout_id` or `seed` | `"seed_100024"` |
| BEHAVIOR-1K | `layout_id` or `instance_id` | `"instance_07"` |
| VLN-CE | `layout_id` or `scene_id` | `"scene_train_04"` |
| Real robot | `layout_id` | `"table_setup_03"` |

`datakit/scripts/validate.py` reports `unique_layouts`, `max_episodes_per_layout`, `layouts_over_cap`, and `episodes_missing_layout_id`. Exceeding the cap is a warning by default and an error with `--strict-layout-cap`.

---

## 4. Train vs. Eval Splits

Official evaluation splits (for example `LIBERO-Plus`, `libero_10` / LIBERO-Long, `VLN-CE val_unseen`, `RoboUniverse-Verified`, official eval seeds) are **welcome**. They just have to be kept separate from training data:

| `dataset_split` | When to use | Required settings |
| --- | --- | --- |
| `train` | Training tasks, scenes, or layouts. | `training_eligible: true` |
| `eval` | Official evaluation splits or OOD suites. | `training_eligible: false` |
| `split_by_episode_meta` | One repo containing both. | Every episode sets `meta.split` to `"train"` or `"eval"`. |

Each benchmark's `holdout_rule` in the registry says which parts belong to `eval`. `datakit/scripts/validate.py` blocks known eval markers (for example `libero_10`) inside a train split.

---

## 5. Real-Robot Outcome Tiers

Real-robot tracks have higher demand and relaxed setup rules (see the per-setup cap above). Two outcome tiers are both welcome but must never be mixed unlabeled:

| `outcome_tier` | Meaning | Episode labels |
| --- | --- | --- |
| `success_complete` | The task goal is completed end to end. | `meta.success: true`, `meta.outcome_tier: "success_complete"` |
| `goal_directed_partial` | The trajectory correctly approaches or advances toward the goal (valid grounding, aligned reach/grasp, meaningful subtask progress) without final completion. | `meta.success: false`, `meta.outcome_tier: "goal_directed_partial"` |

- Prefer separate submissions per tier (`dataset_meta.outcome_tier` set to one tier).
- If both are in one repo, set `dataset_meta.outcome_tier: "split_by_episode_meta"` and label every episode.
- Mixing partial trajectories into `success_complete`, or marking a partial trajectory `meta.success: true`, is a blocking validation error.

---

## 6. Benchmark Overview

Reference layout counts and split boundaries (from `starRoboEval` service specs and upstream benchmark documentation). The registry files are authoritative if numbers differ.

| Benchmark (`id`) | Open tasks | Native train layouts / seeds | Wave-1 lanes | Wave-1 cap | Eval split |
| --- | ---: | --- | ---: | ---: | --- |
| `libero` | 130 (120 train + 10 eval) | 50 initial states / task | 4 | 25,000 | `libero_10` (LIBERO-Long) and official eval states |
| `robocasa365` | ~315 | 45+ seeded scenarios / task | 4 | 30,000 | 50 unseen target eval tasks and official `50x5` eval seeds |
| `robotwin` | 50 | 95 expert-screened seeds / task | 4 | 25,000 | Official `50x5` eval seeds |
| `robodojo` | 42 | 45 reset-stable layouts / task | 4 | 20,000 | Official `42x5` eval layouts |
| `simplerenv` | 15 | Visual matching & variant setups (Google + WidowX) | 3 | 8,000 | Official `15x5` eval episodes |
| `calvin` | 34 | Env A/B/C training splits | 3 | 5,000 | Env D (`34x5` and `calvin-chain0000-0999`) |
| `vla_arena` | 170 | 5 train trials / task across L0-L2 x 4 categories | 2 | 9,000 | Official `170x5` test cases |
| `robolab` | 120 | Isaac Lab procedural layouts (3 axes x 3 tiers) | 3 | 12,000 | Official RoboLab-120 / RoboLab-Long eval splits |
| `robowild` | 341 | 38 furnished scenes x 4 embodiments | 3 | 18,000 | Held-out RoboWild eval tasks |
| `robouniverse_10k` | 10,307 | 4,132 Franka + 6,675 AgileX Piper Real2Sim envs | 3 | 50,000 | 500 RoboUniverse-Verified zero-shot tasks |
| `behavior` | 1,000 (50 Challenge + 950 B1K) | 50 OmniGibson scenes | 3 | 20,000 | Official BEHAVIOR Challenge eval instances |
| `domino` | 35 | 95 screened dynamic entries / task | 2 | 18,000 | Official `35x5` eval entries |
| `vln_ce` | 90 scenes | 61 train scenes (10,819 R2R routes + RxR) | 2 | 10,000 | `val_seen`, `val_unseen` (11 scenes / 1,839 routes), and test |
| `metaworld` | 50 | 45 train goals / task (MT50) | 1 | 23,000 | Official `50x5` eval goals |
| `robocasa_tabletop` | 24 | 8 train seeds / task (GR-1 humanoid) | 1 | 2,000 | Official `24x2` eval seeds |
| `simple_humanoid` | 12 | 25 train setups / task (Unitree G1) | 1 | 3,000 | Official `12x5` DR0 eval episodes |
| `real_franka` | Open | Real setups, `<= 20 / setup`, two tiers | 6 | 20,000 | 10% unseen object/position split |
| `real_bimanual` | ~30+ | Real setups + Table30, `<= 20 / setup`, two tiers | 4 | 15,000 | Official RoboChallenge online test configs |
| `real_humanoid_umi` | Open | Real setups, `<= 20 / setup`, two tiers (G1 / UMI / SO-101) | 4 | 15,000 | Document calibration in `contract.json` |
| `libero_plus` | 40x7 | Official OOD eval suites | 2 | 5,000 | Entire benchmark is `eval` (`training_eligible: false`) |
