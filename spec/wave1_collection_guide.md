# ShareRUA Wave-1 Collection Quota & Coexistence Guide

This document is the repository-side specification for **Wave 1** trajectory collection quotas, per-layout diversity limits, and multi-contributor coexistence rules across ShareRUA benchmarks.

---

## 1. Wave-1 Overview

To keep Wave 1 high-signal, diverse, and reviewable for the initial **ShareRUA Dataset Release & Technical Report**:

- **Target Wave-1 Contributors**: ~**50** validated contributor submissions / teams overall.
- **Per-Benchmark Wave-1 Cap**: Each benchmark in [`registry/wishlist.json`](../registry/wishlist.json) declares both an episode cap (`target_episodes`) and a Wave-1 parallel lane slot cap (`wave1_max_lanes`, summing to 50 across the 19 trainable benchmarks).
- **Per-Layout Diversity Cap**: Within any single `(rollout_method x cot_pattern)` lane, submit at most **10 trajectories per layout** (`<= 10 eps / layout`).
- **Non-Conflicting Parallel Coexistence**: Different rollout methods or different CoT patterns on the same benchmark do **not** conflict; each distinct lane receives its own independent `<= 10 trajectories / layout` quota within the benchmark's Wave-1 cap.
- **Recommended Physically Grounded Action Spaces (Custom Allowed)**: We recommend **physically meaningful action spaces first** (such as `delta EEF pose`, `absolute EEF pose`, or physical joint / body / skeleton poses with explicit coordinate frames and physical units like `m`, `rad`, and explicit gripper open/close semantics) over opaque normalized vectors. See [`spec/rollout_schema.md`](rollout_schema.md#4-contractjson-physical-observation--action-contract) for details. Any action space listed in [`registry/wishlist.json`](../registry/wishlist.json) is a **non-binding reference example only**; contributors are free to declare their own actual action space truthfully in their PR's `contract.json`, which is automatically surfaced on their dataset card upon merge.

---

## 2. Parallel Coexistence vs. Replacement (`Method x CoT Pattern`)

A benchmark (such as `libero`, `robocasa365`, or `robodojo`) is **not** a single-winner slot. ShareRUA identifies each submission's lane by the tuple in `submission.json -> dataset_meta`:

```text
lane_signature = (benchmark_id, data_origin, rollout_method, cot_pattern)
```

Supported `cot_pattern` values (see [`spec/submission.schema.json`](submission.schema.json)):
- `none_direct_action`: Direct action output without `<think>` blocks.
- `stepwise_visual_cot`: Closed-loop turn-by-turn visual reasoning from online policy/eval rollouts.
- `keyframe_rationale`: Grounded manipulation rationales attached to sparse offline demonstration keyframes.
- `error_recovery_branch`: Failure detection, recovery, or replanning traces (e.g., RL rollouts or perturbation retries).
- `code_execution_trace`: Programmatic control / tool-use / execution-receipt reasoning traces.
- `subtask_plan_cot`: Long-horizon subtask decomposition and progress-tracking CoT.
- `other`: Custom reasoning format documented in `cot_pattern_note`.

### How PR Audit Evaluates Overlap (`sharerua audit-pr`)
1. **Distinct `rollout_method` or `cot_pattern`** on the same `benchmark_id`:
   - Marked **`PARALLEL_NON_CONFLICTING`**.
   - Independent `<= 10 trajectories / layout` quota applies; both contributors are credited on the Contributors Wall and Technical Report.
   - Example: on `libero`, Contributor A (`evaluation_rollout` + `stepwise_visual_cot`), Contributor B (`rl_rollout` + `error_recovery_branch`), Contributor C (`teleop_demo` + `keyframe_rationale`), and Contributor D (`code_as_policy` + `code_execution_trace`) all coexist cleanly.
2. **Same `(benchmark_id, data_origin, rollout_method, cot_pattern)`**:
   - Marked **`POTENTIAL_OVERLAP`** for reviewer inspection:
     - If covering **disjoint tasks or layouts** -> accept as an incremental shard.
     - If fixing physical contract, CoT grounding, or holdout defects in an existing submission -> submit with `contribution_type: "replacement_dataset"` and `supersedes`.

---

## 3. Recording `layout_id` & Automated Validation

To prevent repetitive sampling on a single easy initial state, record the native layout identifier in each episode's `meta` inside `rollouts.jsonl`:

| Benchmark Type | Recommended `meta` Field | Example |
| --- | --- | --- |
| LIBERO / VLA-Arena | `layout_id` or `initial_state_id` | `"init_state_12"` |
| RoboDojo | `layout_id` | `"layout_17"` |
| RoboCasa365 / RoboTwin / DOMINO | `layout_id` or `seed` | `"seed_100024"` |
| BEHAVIOR-1K | `layout_id` or `instance_id` | `"instance_07"` |
| VLN-CE | `layout_id` or `scene_id` | `"scene_train_04"` |
| Real Robot | `layout_id` | `"table_setup_03"` |

`python3 -m sharerua validate <dataset_dir>` automatically computes:
- `stats.unique_layouts`: distinct `(task, layout_id)` pairs
- `stats.max_episodes_per_layout`: maximum episodes found on any single layout
- `stats.layouts_over_cap`: count of layouts exceeding `--max-per-layout` (default `10`)
- Default mode emits a `WARNING` (keeping historical datasets reviewable); pass `--strict-layout-cap` to fail hard when any layout exceeds 10 trajectories.

---

## 4. Real-Robot Priority & Strict Two-Tier Outcome Separation

Real-robot trajectories (`real_franka`, `real_bimanual`, `real_humanoid_umi`, or `custom_real_*`) carry **higher community demand** and **more flexible collection rules** than simulation benchmarks (higher Wave-1 lane allocation and relaxed per-setup cap, e.g. up to 20 trajectories per physical setup rather than strict simulator seed grids).

However, real-robot datasets **must strictly separate** two distinct outcome tiers so downstream trainers never confuse verified task completion with partial progress:

| Outcome Tier (`outcome_tier`) | Meaning | Required Episode Labels |
| --- | --- | --- |
| **`success_complete`** | High-quality trajectories that **successfully complete the task goal** end to end. | `meta.success = true`, `meta.outcome_tier = "success_complete"` |
| **`goal_directed_partial`** | Trajectories that **correctly approach / advance toward the goal** (valid visual grounding, aligned reach/grasp, meaningful subtask progress or recovery) even without final binary completion. | `meta.success = false`, `meta.outcome_tier = "goal_directed_partial"` |

**Strict Separation Rules (enforced by `sharerua validate`)**:
- Prefer submitting `success_complete` and `goal_directed_partial` as **separate datasets** (setting `dataset_meta.outcome_tier` to `"success_complete"` or `"goal_directed_partial"` respectively).
- If hosted inside one repository, set `dataset_meta.outcome_tier = "split_by_episode_meta"` and label **every single episode** with `meta.outcome_tier` so loaders can partition the two tiers deterministically.
- Mixing unlabelled partial trajectories into a `success_complete` submission, or labelling a `goal_directed_partial` episode with `meta.success = true`, triggers a **blocking validation `ERROR`**.

---

## 5. Train vs. Eval Split Separation (`train` / `eval`)

Benchmarks or subsets marked as **eval splits** (such as `LIBERO-Plus`, `libero_10` / `LIBERO-Long`, `VLN-CE val_unseen`, `RoboUniverse-Verified`, or official benchmark eval seeds) are **NOT excluded from ShareRUA collection**. We welcome trajectories from evaluation rollouts on those splits too (e.g., for evaluation analysis, failure/recovery studies, and cross-model comparison).

The requirement is **strict separation between `train` and `eval` splits** so training pools stay uncontaminated:

| Split (`dataset_split`) | When to Use | Required Settings |
| --- | --- | --- |
| **`train`** | Trajectories from training scenes, training tasks, or non-holdout layouts eligible for model training. | `dataset_split: "train"`, `training_eligible: true` |
| **`eval`** | Trajectories from official evaluation splits / OOD holdout suites (e.g., `LIBERO-Plus`, `libero_10`, `val_unseen`). | `dataset_split: "eval"`, `training_eligible: false` |
| **`split_by_episode_meta`** | Single dataset repo containing both train and eval trajectories cleanly partitioned per episode. | `dataset_split: "split_by_episode_meta"` and every episode sets `meta.split` (`"train"` or `"eval"`) |

---

## 6. Benchmark Native Layout Universe & Wave-1 Allocation

Reference layout counts and train/eval split boundaries (derived from `starRoboEval` service specifications and upstream benchmark documentation):

| Benchmark (`id`) | Open Tasks | Native Train Layouts / Seeds (separate eval split) | Wave-1 Max Lanes | Current Wave-1 Cap | Train / Eval Split Rule |
| --- | ---: | --- | ---: | ---: | --- |
| `libero` | 130 (120 train + 10 eval) | 50 initial states / task (Spatial/Object/Goal/90/10) | 4 | 25,000 | Separate `libero_10` (LIBERO-Long) & official eval states into `eval` split |
| `robocasa365` | ~315 | 45+ seeded scenarios / task | 4 | 30,000 | Separate 50 unseen target eval tasks & official `50x5` eval seeds into `eval` split |
| `robotwin` | 50 | 95 expert-screened seeds / task | 4 | 25,000 | Separate official `50x5` eval seeds into `eval` split |
| `robodojo` | 42 | 45 reset-stable layouts / task | 4 | 20,000 | Separate official `42x5` eval layouts into `eval` split |
| `simplerenv` | 15 | Visual matching & variant setups (Google + WidowX) | 3 | 8,000 | Separate official `15x5` eval episodes into `eval` split |
| `calvin` | 34 | Env A/B/C training splits | 3 | 5,000 | Separate Env D (`34x5` & `calvin-chain0000-0999`) into `eval` split |
| `vla_arena` | 170 | 5 train trials / task across L0-L2 x 4 categories | 2 | 9,000 | Separate official `170x5` test cases into `eval` split |
| `robolab` | 120 | NVIDIA Isaac Lab procedural layouts (3 axes x 3 tiers) | 3 | 12,000 | Separate official RoboLab-120 / RoboLab-Long eval splits into `eval` split |
| `robowild` | 341 | 38 furnished scenes x 4 embodiments (4,480 objects) | 3 | 18,000 | Separate held-out RoboWild eval tasks into `eval` split |
| `robouniverse_10k` | 10,307 | 4,132 Franka + 6,675 AgileX Piper Real2Sim envs | 3 | 50,000 | Separate 500 RoboUniverse-Verified zero-shot tasks into `eval` split |
| `behavior` | 1,000 (50 Challenge + 950 B1K) | 50 interactive OmniGibson scenes (10,000 official demos) | 3 | 20,000 | Separate official BEHAVIOR Challenge eval instances into `eval` split |
| `domino` | 35 | 95 screened dynamic entries / task | 2 | 18,000 | Separate official `35x5` eval entries into `eval` split |
| `vln_ce` | 90 scenes | 61 train scenes (10,819 R2R routes + RxR) | 2 | 10,000 | Separate `val_seen`, `val_unseen` (11 scenes / 1,839 routes) & test into `eval` split |
| `metaworld` | 50 | 45 train goals / task (MT50 Easy-Very Hard) | 1 | 23,000 | Separate official `50x5` eval goals into `eval` split |
| `robocasa_tabletop` | 24 | 8 train seeds / task (GR-1 29-DoF humanoid) | 1 | 2,000 | Separate official `24x2` eval seeds into `eval` split |
| `simple_humanoid` | 12 | 25 train setups / task (DR0-DR2, Unitree G1 36-DoF) | 1 | 3,000 | Separate official `12x5` DR0 eval episodes into `eval` split |
| `real_franka` | Open | Relaxed real setups (`<= 20/setup`), 2 strict tiers (`success_complete` / `goal_directed_partial`) | 6 | 20,000 | Separate 10% unseen object/position split into `eval` |
| `real_bimanual` | ~30+ | Relaxed real setups + Table30 (`<= 20/setup`), 2 strict tiers | 4 | 15,000 | Separate official RoboChallenge online test configs into `eval` split |
| `real_humanoid_umi` | Open | Relaxed real setups (`<= 20/setup`), 2 strict tiers (G1 / UMI / SO-101) | 4 | 15,000 | Document lens/hardware calibration in `contract.json` |
| `libero_plus` | 40x7 | Official OOD eval rollout suites (`eval` split) | 2 | 5,000 | Welcome into `eval` split (`dataset_split="eval"`, `training_eligible=false`); keep separated from `train` |

> **Note**: Numbers in [`registry/wishlist.json`](../registry/wishlist.json) are the single source of truth for CI (`audit-pr`) and the web portal (`build-site`). Maintainers may tune per-benchmark caps as Wave 1 progresses.
