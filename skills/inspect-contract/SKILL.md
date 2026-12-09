---
name: inspect-contract
description: Inspect a raw robot or embodied-agent dataset, verify train/eval split and real-robot tiers, and lock contract.json and submission.json with user confirmation.
---

# Step 1: Inspect Source Dataset & Lock Physical Contract

1. **Locate Metadata & Sample Records**:
   - Inspect raw files directly in the user's dataset directory before drafting any contract:
   - For **LeRobot v2.1 / v3.0**: Read `meta/info.json`, `meta/tasks.jsonl`, `meta/episodes.jsonl`, plus any `modality.json` or `extras/dataset_meta.json`. Inspect row 0 and a mid-episode row of one Parquet chunk, and decode 1 frame from each MP4 camera stream to verify resolution and PTS alignment.
   - For **Simulation / Harness Agent Logs** (e.g., `events.jsonl` recorded via `starRoboEval` or custom RoboHarness / RL rollout loops): Read `run_manifest.json`, evaluation protocol notes, and `episodes/<id>/events.jsonl` (`episode_start`, `observation`, `policy_decision`, `environment_step`, `episode_end`).
   - For **HDF5 / RLDS / Real-Robot Folders**: List keys/features, shapes, dtypes, attributes, and decode 1 sample image per camera.

2. **Confirm `train` vs. `eval` Split & Real-Robot Two-Tier Separation**:
   - Match the dataset against [`registry/wishlist.json`](../../registry/wishlist.json) (or use `custom_<name>` for a new benchmark/setup).
   - **Train vs. Eval Splits**: Evaluation/holdout benchmarks and splits (such as `libero_10` / `LIBERO-Long`, `LIBERO-Plus`, `VLN-CE val_unseen`, `RoboUniverse-Verified`, or official eval seeds) **are also welcome for collection**. Do not discard them; instead, separate them explicitly via `dataset_split`:
     - `"train"` (`training_eligible: true`): training tasks/layouts only.
     - `"eval"` (`training_eligible: false`): official evaluation splits / OOD suites.
     - `"split_by_episode_meta"`: single repo containing both, with every episode labeled `meta.split = "train"` or `"eval"`.
   - **Real-Robot Two-Tier Separation**: For real-robot datasets (`real_*` or `environment: "real"`), ask whether the trajectories are:
     - `outcome_tier: "success_complete"` (`meta.success = true`): verified task completion end to end.
     - `outcome_tier: "goal_directed_partial"` (`meta.success = false`): valid progress approaching the goal without binary completion.
     - `outcome_tier: "split_by_episode_meta"`: both tiers hosted in one repo, with every episode explicitly setting `meta.outcome_tier`.
     - Never mix unlabeled partial trajectories into `success_complete`, and never mark partial trajectories `meta.success = true`.

3. **Draft `contract.json` & `submission.json`, then Pause for User Confirmation**:
   - **Action Space Recommendation**: Prefer **physically meaningful action spaces** first (`delta EEF pose`, `absolute EEF pose`, or physical joint/body/skeleton poses with explicit coordinate frames and `m`/`rad` units) when choosing an export representation. Wishlist action spaces are reference examples only; always declare the dataset's **actual** action space truthfully in `contract.json` (conforming to [`spec/contract.schema.json`](../../spec/contract.schema.json)).
   - Fill `submission.json -> contributors` (`name`, `github`, `hf`, `affiliation`) accurately with the user (populates the Contributors Wall and **ShareRUA Technical Report** co-authorship roster).
   - Fill `submission.json -> dataset_meta`:
     - `data_origin` (**required**): `evaluation_rollout` | `rl_rollout` | `teleop_demo` | `scripted_demo` | `public_dataset_conversion` | `other`
     - `rollout_method` (recommended): concise label of the collection/rollout method so parallel contributions on the same benchmark coexist cleanly.
     - `cot_pattern` (recommended): `none_direct_action` | `stepwise_visual_cot` | `keyframe_rationale` | `error_recovery_branch` | `code_execution_trace` | `subtask_plan_cot` | `other`.
     - `outcome_tier` (**required for real-robot**, recommended otherwise): `success_complete` | `goal_directed_partial` | `split_by_episode_meta`.
     - Optional/recommended: `harness`, `policy_or_agent`, `environment`, `task_families`, `success_filter`, `collection_period`, `language`, `notes`.
     - **Do not fabricate**: leave uncertain optional fields empty and ask the user directly.
   - Explicitly present and confirm with the user before bulk conversion:
     - Camera ordering (`[cam_0, cam_1, ...]`)
     - State coordinate frame, units, and quaternion convention
     - Action control mode, physical units/frame, and gripper open/close sign
     - `dataset_split`, `rollout_method`, `cot_pattern`, and (for real robots) `outcome_tier`
