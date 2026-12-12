---
license: mit
task_categories:
  - robotics
tags:
  - shareRUA
  - robot-use-agent
  - rua-trajectories
  - embodied-agent
  - robot-trajectories
---

# Minimal Cup-to-Plate Reference Example

Built-in 2-episode multi-turn reference dataset demonstrating ShareRUA's physical contract, user/assistant boundary, and offline trajectory preview.

Part of the **[ShareRUA Open Trajectory Ecosystem](https://github.com/rua-index/ShareRUA)** (collected under **[Hugging Face `shareRUA`](https://huggingface.co/shareRUA)**).

- **Benchmark / Suite**: `libero`
- **Contribution Type**: `new_dataset`
- **Source Track**: `offline_demo_converted` (`cot_source: retrospective_synthetic`)
- **Embodiment**: `franka_panda_single_arm`
- **Contributors**: ShareRUA Maintainers
- **ShareRUA Validation**: `PASS` (`episodes=2`, `supervised_turns=6`)
- **Evaluation Holdout Verified**: `True` — Synthetic 2-episode reference fixture; marked is_example=true and training_eligible=false.

## Visual Trajectory Inspection

Open **`example-minimal-cup-place.html`** in this repository locally in any browser to inspect multi-camera observations, physical states, `<think>` rationales, and supervised actions turn-by-turn.

## Physical Observation & Action Contract (`contract.json`)

### Cameras (Order in `user` Turns)

| Camera ID | Role | Resolution |
| --- | --- | --- |
| `agentview` | external_third_person | [320, 240] |
| `wrist` | eye_in_hand | [320, 240] |

### State Specification (`robot_base`)

| Field | Shape | Unit | Description |
| --- | --- | --- | --- |
| `eef_pos_m` | `[3]` | `m` | End-effector XYZ in base frame |
| `eef_quat_xyzw` | `[4]` | `quaternion_xyzw` | End-effector orientation (x,y,z,w) |
| `gripper_open` | `[1]` | `normalized_0_to_1` | 1.0 open, 0.0 closed |

### Action Specification (`delta_eef_pose`, frame `robot_base`)

| Field | Shape | Unit | Description |
| --- | --- | --- | --- |
| `eef_delta_m` | `[3]` | `m` | Cartesian translation delta in base frame |
| `eef_rot_axis_angle_rad` | `[3]` | `rad` | Axis-angle orientation delta |
| `gripper_cmd` | `[1]` | `discrete_-1_or_1` | -1.0000 open, +1.0000 close |

## Example SFT Usage

`rollouts.jsonl` follows a standard multi-turn multimodal chat format for RUA / VLA supervised fine-tuning (SFT). Example launch with [StarRUA](https://github.com/starVLA/starVLA/tree/main/starRUA):

```bash
export STARVLM_MODEL=./models/Qwen3.5-9B
export ROLLOUT_JSONL=/path/to/example_cup_place/rollouts.jsonl

torchrun --standalone --nproc-per-node=1 --module starVLA.training.train_starRUA \
  --config_yaml starRUA/train_files/config/qwen35.yaml
```
