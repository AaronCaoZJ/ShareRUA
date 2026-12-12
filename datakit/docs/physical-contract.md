# Physical Contract: `contract.json`

This is the single source of truth for physical semantics and action space guidance. Every dataset ships a `contract.json` (schema: [schemas/contract.schema.json](schemas/contract.schema.json)) so downstream multi-embodiment training knows what every number and camera means.

---

## 1. Never Guess Physical Semantics

Resolve each of the following from evidence (metadata, config files, decoded frames), never from column names alone:

- camera order and roles,
- coordinate frame (`robot_base`, `world`, `camera`, `eef`),
- units (`m` vs `cm`, `rad` vs `deg`),
- quaternion order (`xyzw` vs `wxyz`),
- `delta` vs `absolute` control,
- gripper open/close sign and range.

A reliable check: decode two frames `t` and `t+k` of one episode and compare the visible motion with the recorded state/action values (does moving right match `+x`? does closing the gripper match `+1`?). Confirm ambiguous items with the dataset owner before bulk conversion.

---

## 2. Action Space Recommendation (Custom Allowed)

When you have a choice of how to export actions, prefer **physically meaningful action spaces** over opaque normalized controller vectors:

- **`delta EEF pose`**: end-effector translation delta (`m`) + rotation delta (axis-angle / Euler / 6D, `rad`) + explicit gripper command, in a named frame.
- **`absolute EEF pose`**: target end-effector position (`m`) and orientation (`quaternion_xyzw` / `wxyz` / `rot6d`) + gripper command, in a named frame.
- **Physical joint / body / skeleton poses**: joint position or delta targets (`rad`), whole-body joint states, or 3D skeleton poses in `m` / `rad`.

This is a recommendation, not a requirement. The action spaces shown for each benchmark in [`registry/benchmarks/`](../registry/benchmarks/) are reference examples only. If your robot uses another representation (mobile-base velocities, joint torques, discrete skills, tool calls), declare your **actual** action space truthfully. It is shown on your dataset card after merge.

---

## 3. Example

```json
{
  "schema_version": "sharerua.contract.v1",
  "embodiment": "franka_panda_single_arm",
  "control_frequency_hz": 20.0,
  "cameras": [
    {"id": "agentview", "role": "external_third_person", "resolution": [512, 512]},
    {"id": "wrist", "role": "eye_in_hand", "resolution": [512, 512]}
  ],
  "state_spec": {
    "coordinate_frame": "robot_base",
    "fields": [
      {"name": "eef_pos_m", "shape": [3], "unit": "m", "description": "End-effector XYZ position in base frame"},
      {"name": "eef_quat_xyzw", "shape": [4], "unit": "quaternion_xyzw", "description": "End-effector orientation (x, y, z, w)"},
      {"name": "gripper_open", "shape": [1], "unit": "normalized_0_to_1", "description": "1.0 fully open, 0.0 closed"}
    ]
  },
  "action_spec": {
    "control_mode": "delta_eef_pose",
    "coordinate_frame": "robot_base",
    "horizon_steps_per_turn": 1,
    "fields": [
      {"name": "eef_delta_m", "shape": [3], "unit": "m", "description": "Requested Cartesian translation delta"},
      {"name": "eef_rot_axis_angle_rad", "shape": [3], "unit": "rad", "description": "Requested axis-angle rotation delta"},
      {"name": "gripper_cmd", "shape": [1], "unit": "discrete_-1_or_1", "description": "-1.0 open, +1.0 close"}
    ]
  }
}
```

The action DoF shown on the portal and dataset card is the sum of all `action_spec.fields[].shape` products (7 in this example).

In `rollouts.jsonl`, write state in `user` text and actions in `assistant` using the same named keys as the contract fields.
