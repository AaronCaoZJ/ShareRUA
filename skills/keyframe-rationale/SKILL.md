---
name: keyframe-rationale
description: Select sparse manipulation keyframes from demonstrations and generate grounded English <think> rationales without causal leakage.
---

# Step 3 (Optional): Sparse Manipulation Keyframes & Grounded `<think>` Rationales

Use this skill only for `offline_demo_converted` datasets when adding grounded English `<think>` rationales at manipulation keyframes (`cot_source: "retrospective_synthetic"`).

## 1. Select Meaningful Manipulation Events
- Propose candidate keyframes from physical transitions: gripper open/close commands, velocity or direction inflections, pre-grasp alignment, lift/transport, placement alignment, release, and withdrawal.
- Do not subsample every $N$-th frame blindly.
- Confirm selected keyframes against synchronized camera views.

## 2. Write Visually Grounded English Rationales (`<think>...</think>`)
- Provide the multimodal model with: task instruction, **actual decoded camera images** in `contract.json` order, current named `state`, and the recorded `action` (plus field definitions). A filename or numeric template is never a substitute for viewing the images.
- Connect:
  1. Visible spatial relationship between end-effector, target object, and obstacles/receptacles.
  2. Relevant current state values and why the next phase is needed.
  3. How the recorded action delta/target advances that phase (distinguishing a requested command from already-achieved contact; never claim a gripper close command proves a stable grasp).
- Keep rationales concise and grounded (~60–120 English words).
- **Anti-Leakage Check**: Even though the annotator saw the recorded action to explain *why* it makes sense, the exported training `rollouts.jsonl` must keep `user = {task, images, current_state}` and `assistant = "<think>rationale</think>\n" + action_json`.
