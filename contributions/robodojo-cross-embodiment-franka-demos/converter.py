"""Convert the RoboDojo t03 IK-retargeting demos on a single-arm Franka Panda into ShareRUA
rollouts.jsonl.

    python converter.py --out staging

Source: data/t03_retarget_demo/<env_cfg>/t03_a_place_target/<arm>/data/episode_XXXXX.hdf5. ARX X5
expert trajectories of t03_a_place_target (seed 91, layouts 0-19) were retargeted offline with
damped-least-squares IK to the new robot, replayed open loop in Isaac Sim at 50 Hz in a restyled
"showcase" scene and kept only when the task check (final_recheck) passed.

Per episode the 50 Hz recording is taken every second step (25 Hz). One turn covers --chunk steps:
the user turn has the cameras and the decision-time state (simulator end-effector pose, joints,
gripper), the assistant turn the next --chunk commanded joint targets and gripper commands. The HDF5
JPEGs are rgb_as_is (OpenCV-encoded RGB arrays), so a plain OpenCV decode returns RGB.
"""
from __future__ import annotations

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image

HZ = 25
EMBODIMENTS = {
    "franka": {"name": "franka", "env_cfg": "franka_showcase", "arms": [("", "arm")], "joints": 7,
               "cams": (("head", "cam_head"), ("wrist", "cam_wrist")),
               "robot": "single-arm Franka Panda", "embodiment": "single_arm_franka_panda"},
}


def r4(x: float) -> float:
    v = float(Decimal(str(float(x))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    return 0.0 if v == 0 else v


def convert(path: Path, emb: dict, staging: Path, chunk: int) -> dict:
    with h5py.File(path) as f:
        assert f["metadata/jpeg_channel_order"][()].decode() == "rgb_as_is" and bool(f["metadata/success"][()])
        stride = int(f["additional_info/frequency"][()]) // HZ
        idx = np.arange(0, int(f["metadata/frames"][()]), stride)
        instruction = f["instruction"][()].decode()
        layout, seed = int(f["metadata/layout_id"][()]), int(f["metadata/seed"][()])
        arm_used = f["metadata/arm"][()].decode()
        src_ep = int(f["metadata/source_episode"][()])
        data = {}
        for prefix, name in emb["arms"]:
            data[name] = {k: f[f"{kind}/{prefix}{key}"][:][idx] for k, kind, key in (
                ("q", "state", "arm_joint_states"), ("g", "state", "ee_joint_states"), ("pose", "state", "ee_poses"),
                ("aq", "action", "arm_joint_states"), ("ag", "action", "ee_joint_states"))}
        n = len(idx)
        starts = list(range(0, n, chunk))
        jpegs = {cam: [f[f"vision/{key}/colors"][int(idx[i])] for i in starts] for cam, key in emb["cams"]}
    uid = f"{emb['name']}_t03_a_place_target_l{layout:03d}" + ("" if arm_used == "single" else f"_{arm_used}")
    frame_dir = staging / "frames" / uid
    frame_dir.mkdir(parents=True, exist_ok=True)
    names = [name for _, name in emb["arms"]]
    cams = [c for c, _ in emb["cams"]]
    row_desc = ", ".join(f"{a} j1..j7, {a} gripper" for a in names)
    system = (f"Task: {instruction}\n"
              f"Robot: {emb['robot']} in a RoboDojo Isaac Sim scene, world frame in metres.\n"
              f"Each turn you receive the {', '.join(cams)} images and the current state. Reply with a JSON object "
              f"{{\"actions\": [...]}} holding the next {chunk} control steps ({HZ} Hz): one row per step, "
              f"[{row_desc}] = joint position targets in radians and the gripper command (0 closed, 1 open).")
    messages = [{"role": "system", "content": system}]
    supervise = []
    for ti, k in enumerate(starts):
        blocks = []
        for cam in cams:
            rgb = cv2.imdecode(np.frombuffer(jpegs[cam][ti], np.uint8), cv2.IMREAD_COLOR)
            p = frame_dir / f"{ti:03d}_{cam}.jpg"
            Image.fromarray(rgb).save(p, quality=88)
            blocks.append({"type": "image", "image": str(p.relative_to(staging))})
        st = {}
        for a in names:
            st[f"{a}_eef_pos_m"] = [r4(v) for v in data[a]["pose"][k][:3]]
            st[f"{a}_eef_quat_wxyz"] = [r4(v) for v in data[a]["pose"][k][3:]]
            st[f"{a}_gripper_open"] = r4(data[a]["g"][k][0])
            st[f"{a}_joints_rad"] = [r4(v) for v in data[a]["q"][k]]
        blocks.append({"type": "text", "text": f"Step {k} ({k / HZ:.2f}s)\nCamera order: [{', '.join(cams)}]\n"
                                               f"State: {json.dumps(st)}"})
        messages.append({"role": "user", "content": blocks})
        rows = [[v for a in names for v in [*(r4(x) for x in data[a]["aq"][i]), r4(data[a]["ag"][i][0])]]
                for i in range(k, min(k + chunk, n))]
        supervise.append(len(messages))
        messages.append({"role": "assistant", "content": json.dumps({"actions": rows})})
    meta = {
        "episode_id": uid,
        "benchmark": f"custom_robodojo_retarget_{emb['name']}",
        "suite_or_task": "t03_a_place_target",
        "layout_id": f"{emb['env_cfg']}/seed{seed}/t03_a_place_target_{layout}",
        "split": "train",
        "success": True,
        "success_evidence": "Isaac Sim open-loop replay passed the task check (final_recheck: object on the target mat "
                            "within 2 cm, not lifted, gripper open)",
        "instruction": instruction,
        "acting_arm": arm_used,
        "env_cfg": emb["env_cfg"],
        "source": "IK retargeting (DLS tracking) of an ARX X5 scripted-expert episode, replayed open loop",
        "source_robot": "ARX X5 dual arm",
        "source_episode": src_ep,
        "source_frequency_hz": 50,
        "control_frequency_hz": HZ,
        "steps": n,
        "chunk_steps": chunk,
    }
    return {"uid": uid, "messages": messages, "supervise": supervise, "meta": meta}


def contract(emb: dict, chunk: int) -> dict:
    names = [name for _, name in emb["arms"]]
    cams = [{"id": c, "role": "external_third_person" if c == "head" else "eye_in_hand",
             "resolution": [640, 480]} for c, _ in emb["cams"]]
    fields, acts = [], []
    for a in names:
        fields += [
            {"name": f"{a}_eef_pos_m", "shape": [3], "unit": "m", "description": "simulator end-effector position"},
            {"name": f"{a}_eef_quat_wxyz", "shape": [4], "unit": "quaternion_wxyz",
             "description": "simulator end-effector orientation (Isaac Lab wxyz)"},
            {"name": f"{a}_gripper_open", "shape": [1], "unit": "normalized_0_to_1", "description": "measured, 1 open"},
            {"name": f"{a}_joints_rad", "shape": [7], "unit": "rad", "description": "measured arm joints"},
        ]
        acts += [
            {"name": f"{a}_joint_targets", "shape": [7], "unit": "rad", "description": "commanded arm joint positions"},
            {"name": f"{a}_gripper_cmd", "shape": [1], "unit": "normalized_0_to_1", "description": "0 closed, 1 open"},
        ]
    return {
        "schema_version": "sharerua.contract.v1",
        "embodiment": emb["embodiment"],
        "execution_paradigm": "direct_action",
        "control_frequency_hz": HZ,
        "cameras": cams,
        "state_spec": {"coordinate_frame": "robodojo_world", "fields": fields},
        "action_spec": {"control_mode": "absolute_joint_position_chunk", "coordinate_frame": "joint_space",
                        "horizon_steps_per_turn": chunk, "fields": acts,
                        "description": "An actions list in time order, one row per control step; the fields describe "
                                       "one row in this order. The last chunk may be shorter. No padding."},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path.home() / "Code/RoboDojo/data/t03_retarget_demo")
    p.add_argument("--embodiment", choices=sorted(EMBODIMENTS), default="franka")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    emb = EMBODIMENTS[args.embodiment]
    staging = args.out.resolve()
    (staging / "frames").mkdir(parents=True, exist_ok=True)
    files = sorted((args.data / emb["env_cfg"] / "t03_a_place_target").glob("*/data/episode_*.hdf5"))
    if args.limit:
        files = files[: args.limit]
    with (staging / "rollouts.jsonl").open("w") as fh:
        for path in files:
            fh.write(json.dumps(convert(path, emb, staging, args.chunk)) + "\n")
    (staging / "contract.json").write_text(json.dumps(contract(emb, args.chunk), indent=2))
    print(json.dumps({"embodiment": args.embodiment, "episodes": len(files)}))


if __name__ == "__main__":
    main()
