---
name: inspect-contract
description: Inspect a raw robot or embodied-agent dataset, verify split holdouts, and draft contract.json and submission.json with human confirmation.
---

# Step 1: Inspect Source Dataset & Lock Physical Contract

1. **Locate Metadata & Sample Records**:
   - For **LeRobot v2.1 / v3.0**: Read `meta/info.json`, `meta/tasks.jsonl`, `meta/episodes.jsonl`, plus any `modality.json` or `extras/dataset_meta.json`. Read row 0 and a mid-episode row of one Parquet chunk, and decode 1 frame from each MP4 camera stream to verify resolution and PTS alignment.
   - For **Simulation Agent Interaction Logs** (e.g., recorded via `starRoboEval` services): Read `run_manifest.json`, environment `EVALUATION_PROTOCOL.md`, and `episodes/<id>/events.jsonl` (`episode_start`, `observation`, `policy_decision`, `environment_step`, `episode_end`).
   - For **HDF5 / RLDS / Custom JSONL**: List keys/features, shapes, dtypes, attributes, and decode 1 sample image per camera.

2. **Check Evaluation Holdouts**:
   - Match the dataset against `registry/wishlist.json`.
   - Confirm how successful episodes are identified (`reward == 1`, `done == True`, native evaluator receipt, or human curation) and verify zero overlap with held-out evaluation splits (e.g., `libero_10` / `LIBERO-Long`, `VLN-CE val_unseen`, official test seeds).

3. **Draft `contract.json` & `submission.json` (`dataset_meta`), then Pause for User Confirmation**:
   - Write `contract.json` matching `spec/contract.schema.json`.
   - Fill `submission.json -> contributors` (`name`, `github`, `hf`, `affiliation`) accurately with the user—all valid contributors are listed on the public Contributors Wall and invited to co-author the final **ShareRUA Technical Report**.
   - Fill `submission.json -> dataset_meta` (drives the ShareRUA Data Dashboard):
     - `data_origin` (**required**): `evaluation_rollout` | `rl_rollout` | `teleop_demo` | `scripted_demo` | `public_dataset_conversion` | `other`
     - Recommended fields: `harness`, `policy_or_agent`, `environment`, `task_families`, `success_filter` (`success_only` | `includes_failures` | `recovery_branches` | `unfiltered`), `collection_period`, `language`, `notes`.
     - **Do not fabricate**: leave uncertain optional fields empty and ask the user directly.
   - Explicitly show the user:
     - Camera ordering (`[cam_0, cam_1, ...]`)
     - State coordinate frame, units, and quaternion convention
     - Action control mode (`delta` vs `absolute`, scaling factors, gripper open vs close values)
   - Proceed to bulk conversion only after the user confirms or clarifies ambiguous fields.
