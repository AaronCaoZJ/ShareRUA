---
name: convert-rollouts
description: Convert native embodied-agent logs or robot demonstrations into ShareRUA RUA trajectory rollouts.jsonl and relative frames/.
---

# Step 2: Convert Source Trajectories into RUA Trajectory `rollouts.jsonl`

Write a self-contained `converter.py` inside your output directory (`workspace/<slug>/converter.py`) so the conversion is auditable and reproducible.

## Track A (`native_agentic`): Closed-Loop Agent Rollouts
- Keep one JSONL line per successful multi-turn episode (`system` -> `user` -> `assistant` -> `user` -> `assistant` ...).
- Put camera images (`{"type": "image", "image": "frames/..."}`) and observed state / execution feedback (`{"type": "text", "text": "..."}`) in the corresponding `user` message.
- Keep the model's exact decision-time reasoning (`<think>...</think>`) and action/tool JSON in `assistant`.
- If an episode includes un-supervised prefix turns (e.g., an error prefix before teacher recovery), set `"supervise"` to the zero-based indices of the supervised `assistant` turns.

## Track B (`offline_demo_converted`): Demonstrations & Teleoperation
- Resolve shared-video offsets carefully! For LeRobot shared MP4s, compute each camera's exact episode offset (`from_timestamp`) or presentation timestamp (PTS) rather than confusing local episode step indices with shared-video frame indices. Decode boundary frames to verify alignment.
- Round exported continuous `state` and `action` components to **4 decimal places** (`Decimal.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)`), serialized as JSON numbers (suppressing `-0.0`). Do not renormalize rounded quaternions.
- Represent `state` inside `user` text and `action` inside `assistant` using named JSON keys matching `contract.json` so multi-embodiment VLMs can read physical semantics unambiguously.
- Never place the ground-truth action, future observations, or episode-end reward in `user` messages.
