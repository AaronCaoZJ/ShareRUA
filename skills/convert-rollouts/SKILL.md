---
name: convert-rollouts
description: Convert native embodied-agent logs or robot demonstrations into ShareRUA RUA trajectory rollouts.jsonl and relative frames/, preserving layout IDs, train/eval splits, and real-robot tiers.
---

# Step 2: Convert Source Trajectories into RUA Trajectory `rollouts.jsonl`

Write a self-contained `converter.py` inside your output directory (`workspace/<slug>/converter.py`) so the conversion is auditable and reproducible.

## Shared Requirements (All Tracks)
- **Layout Diversity & Metadata (`meta`)**:
  - Record `meta.layout_id` (or `initial_state_id` / `scene_id` / `instance_id` / `seed`) on every episode whenever available.
  - Respect Wave-1 per-layout diversity limits within a single `(rollout_method x cot_pattern)` lane: keep at most **10 trajectories per layout** for simulation benchmarks (and up to **20 trajectories per physical setup** for real-robot tracks).
  - If hosting both train and eval trajectories inside one repo (`dataset_split: "split_by_episode_meta"`), set `meta.split` (`"train"` or `"eval"`) on **every** episode.
  - For real-robot datasets (or any submission using `outcome_tier`), set `meta.outcome_tier` (`"success_complete"` with `meta.success: true`, or `"goal_directed_partial"` with `meta.success: false`) consistently on every episode.
- **Causal Anti-Leakage**:
  - Put camera images (`{"type": "image", "image": "frames/..."}`) and decision-time state/feedback strictly inside `"user"` messages in exact `contract.json` camera order.
  - Never place ground-truth current actions, `<think>` rationales, future observations, or episode-end success flags inside `"user"` messages.

## Track A (`native_agentic`): Closed-Loop Agent / RL / Eval Rollouts
- Keep one JSONL line per multi-turn episode (`system` -> `user` -> `assistant` -> `user` -> `assistant` ...).
- Keep the model's exact decision-time reasoning (`<think>...</think>`) and action payload (continuous JSON action, discrete waypoint, or tool-call/code block) in `"assistant"`.
- Text-only execution receipt / error feedback `"user"` turns (0 images) are allowed between camera turns.
- If an episode includes un-supervised prefix turns (e.g., an error prefix before teacher recovery), set `"supervise"` to the zero-based indices of the supervised `"assistant"` turns.

## Track B (`offline_demo_converted`): Demonstrations & Teleoperation
- Resolve shared-video offsets carefully! For LeRobot shared MP4s, compute each camera's exact episode offset (`from_timestamp`) or presentation timestamp (PTS) rather than confusing local episode step indices with shared-video frame indices. Decode boundary frames to verify alignment.
- Round exported continuous `state` and `action` components to **4 decimal places** (`Decimal.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)`, serialized as JSON numbers with `-0.0` suppressed). Do not silently renormalize rounded quaternions.
- Represent `state` inside `"user"` text and `action` inside `"assistant"` using named JSON keys matching `contract.json` (preferring physically grounded `delta EEF pose`, `absolute EEF pose`, or physical joint/skeleton pose when exporting).
