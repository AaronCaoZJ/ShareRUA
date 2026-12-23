---
name: 3-keyframe-rationale
description: Step 3 (optional). Select sparse manipulation keyframes from demonstrations and write grounded English <think> rationales without causal leakage.
---

# Step 3 (Optional): Keyframes and Grounded `<think>` Rationales

Use only for `offline_demo_converted` datasets that add rationales (`cot_source: "retrospective_synthetic"`, `cot_pattern: "keyframe_rationale"`). The leakage rule in [data-format.md](../../docs/data-format.md#4-causal-anti-leakage-rule) still applies to the exported data.

## 1. Select Meaningful Keyframes

- Propose candidates from physical transitions: gripper open/close commands, velocity or direction changes, pre-grasp alignment, lift/transport, placement alignment, release, withdrawal.
- Do not subsample every N-th frame blindly.
- Confirm selected keyframes against the synchronized camera views.
- **For simulation demos (strongly recommended)**: replay the selected keyframe/chunk `assistant` action sequence back in the source simulator from the matching initial state before bulk rationale generation to verify that the downsampled actions still succeed in simulation (record the replay result in `dataset_meta.notes`, or note if the simulator is unavailable locally).

## 2. Write Grounded Rationales

- Give the model the task instruction, the **actual decoded images** in contract order, the current named state, and the recorded action with field definitions. A filename is never a substitute for looking at the images.
- Each rationale connects:
  1. the visible spatial relation between end-effector, target, and obstacles or receptacles;
  2. the relevant state values and why the next phase is needed;
  3. how the recorded action advances that phase (a close command is a request, not proof of a stable grasp).
- Keep it concise: about 60-120 English words.
- The annotator may see the recorded action to explain it, but the exported turn stays `user = {task, images, current state}` and `assistant = "<think>rationale</think>\n" + action`.
