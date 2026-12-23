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

## 2. Observation State & Action Space Recommendation (Custom Allowed)

### Observation State (`state_spec`, Strongly Recommended for Converted Data)

When converting trajectories (`offline_demo_converted` or `projected_execution`), **include explicit decision-time proprioceptive `state` in observation turns** rather than images alone, and **prefer physically interpretable EEF state** over opaque joint-only vectors so VLMs can ground metric spatial reasoning directly:

- **Preferred (EEF-interpretable state)** in a named `coordinate_frame` (`robot_base` or `world`):
  - End-effector position (`eef_pos_m` in `m`, or per-arm `left_arm`/`right_arm` XYZ)
  - End-effector orientation (`eef_quat_xyzw`, `eef_quat_wxyz`, `eef_rpy_rad`, or `eef_rot6d`)
  - Explicit gripper opening/width (`gripper_open`, `gripper_width_m`, or `gripper_qpos` with open/close semantics declared)
- **Joint + EEF together**: if the source data has both joint angles and EEF pose (or EEF pose is cleanly derivable via verified FK/simulator metadata without guessing), include EEF state and optionally keep `joint_pos_rad` alongside it.
- **No fabrication**: if EEF state is genuinely unavailable in the source data, export the real physical joint/base state truthfully (or `fields: []` for truly vision-only native policies). Never guess or invent EEF numbers.

### Action Space (`action_spec`)

When you have a choice of how to export actions, prefer **physically meaningful action spaces** over opaque normalized controller vectors:

- **`delta EEF pose`**: end-effector translation delta (`m`) + rotation delta (axis-angle / Euler / 6D, `rad`) + explicit gripper command, in a named frame.
- **`absolute EEF pose`**: target end-effector position (`m`) and orientation (`quaternion_xyzw` / `wxyz` / `rot6d`) + gripper command, in a named frame.
- **Physical joint / body / skeleton poses**: joint position or delta targets (`rad`), whole-body joint states, or 3D skeleton poses in `m` / `rad`.

This is a recommendation, not a requirement. The action spaces shown for each benchmark in [`registry/benchmarks/`](../registry/benchmarks/) are reference examples only. If your robot uses another representation (mobile-base velocities, joint torques, discrete skills, tool calls, or Python code policies), declare your **actual** action space truthfully. It is shown on your dataset card after merge.

### Layer 2: Execution Interface Contract (For Tool-Calling, Code-as-Policies, CLI & Harness RUA)

Physical semantics (`embodiment`, `cameras`, `state_spec`, `action_spec` frame and units) are **always required** even when the agent acts through high-level tools or Python code (downstream trainers still need to know whether `move_to([0.3, 0.1, 0.2])` is in meters or centimeters and in `robot_base` or `world` frame).

For non-direct-action RUA datasets, add the optional execution interface layer to `contract.json`:
- `execution_paradigm`: one of `direct_action`, `tool_calling`, `code_as_policy`, `cli_coding_agent`, `hierarchical_harness`, or `hybrid`.
- `runtime_spec` *(optional object)*:
  - `sandbox_type`: e.g. `python_repl_stateful`, `stateless_tool_api`, `mcp_ros2`, `cli_wrapper`, `system2_vla_harness`.
  - `helper_symbols`: list of helper functions or allowed CLI subcommands exposed to the agent (e.g. `["move_ee", "gripper", "frames", "deproject"]`).
  - `helper_api_doc`: brief summary or URL describing the exposed helper library or MCP server contract.
  - `harness_guards`: active safety/validation guards (e.g. `["workspace_bounds", "schema_retry"]`).
  - `action_granularity`: `stepwise`, `action_chunk`, `skill_macro`, `program_block`, or `mixed`.
  - `active_vision_tools`: `true` when perception tools (e.g. `image_zoom_in`, `crop`, `Read`) return images directly inside `role: "tool"` messages.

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

---

## 4. Simulation Replay Verification (Strongly Recommended for Relabeled Sim Data)

When converting or relabeling high-frequency **simulation** demonstrations (VLA datasets, teleop, or scripted demos) into sparse keyframes, action chunks, or transformed coordinate frames, static JSON validation alone cannot catch subtle physical bugs such as axis/quaternion order mismatches, inverted gripper signs, unit scaling errors, or overly sparse keyframe cuts that miss critical grasp contacts.

Whenever the source simulator is available locally, **simulation replay verification is strongly recommended** before bulk packaging:
1. Reset the source simulator to each episode's original initial state (`layout_id` / `seed` / `init_state`).
2. Feed the exported ShareRUA `assistant` action sequence (keyframe targets, action chunks, or tool calls) back into the simulator step by step.
3. Verify that replaying the exported actions still achieves task success (`success == true`) and that replayed observations/EEF states match the stored frames; drop or adjust trajectories that fail due to keyframe downsampling or coordinate transformation.
4. Record the replay pass rate (e.g., `replayed 5/5 sample episodes, 100% success` or full-set replay rate)—or note briefly if the simulator was unavailable locally—in `submission.json -> dataset_meta.notes` and your PR description.
