"""Convert RoboDojo ARX X5 fluid / granular-media expert demos into ShareRUA rollouts.jsonl.

    python converter.py --out staging [--limit 3] [--workers 8]

Source (RoboDojo data_format_version v1.0 HDF5, saved only when the task scored full marks):
  data/media_demos  12 tasks f01..f63, env_cfg arx_x5_fluid, seed 90, 25 or 50 Hz

Per episode, 50 Hz recordings are taken every second step so every row is 25 Hz. One turn covers
--chunk steps: the user turn has the three cameras and the decision-time state, the assistant turn
the next --chunk commanded steps as world-frame grasp-point EEF targets (forward kinematics of the
commanded joints with the ARX X5 URDF from Fast-RUA rua_harness; same X5 base poses as arx_x5) plus
the gripper opening command.

The HDF5 JPEGs were encoded from RGB arrays by OpenCV (jpeg_channel_order=rgb_as_is), so a plain
OpenCV decode returns RGB; frames are re-encoded as true-color JPEG.
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image

from rua_harness.motion.chain import ArmChain

ARMS = ("left", "right")
CAMS = (("head", "cam_head"), ("left_wrist", "cam_left_wrist"), ("right_wrist", "cam_right_wrist"))
HZ = 25
SOURCES = {
    "fluid": {"folder": "media_demos", "family": "fluid_granular_manipulation", "env_cfg": "arx_x5_fluid",
              "benchmark": "custom_robodojo_fluid_media", "prefix": "fluid"},
}


def r4(x: float) -> float:
    v = float(Decimal(str(float(x))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    return 0.0 if v == 0 else v


def quat_wxyz(R: np.ndarray) -> list[float]:
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q) / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q.tolist()


def eef(chain: ArmChain, q) -> list[float]:
    pose = chain.grasp_pose(q)
    return [*pose[:3, 3].tolist(), *quat_wxyz(pose[:3, :3])]


def episodes(root: Path, source: str) -> list[dict]:
    src = SOURCES[source]
    manifest = json.loads((root / src["folder"] / "manifest.json").read_text())["episodes"]
    return [{**d, **src, "file": str(root / src["folder"] / d["path"])} for d in manifest]


def convert(job) -> dict:
    d, staging, chunk = job
    task, layout = d["task"], d["layout_id"]
    uid = f"{d['prefix']}_{task}_l{layout:03d}_{d['arm']}_{Path(d['file']).stem.split('_')[-1]}"
    frame_dir = staging / "frames" / uid
    frame_dir.mkdir(parents=True, exist_ok=True)
    chains = {arm: ArmChain.for_arm(arm) for arm in ARMS}
    with h5py.File(d["file"]) as f:
        assert f["metadata/jpeg_channel_order"][()].decode() == "rgb_as_is"
        source_hz = int(f["additional_info/frequency"][()])
        stride = source_hz // HZ
        instruction = f["instruction"][()].decode()
        seed = int(f["metadata/seed"][()])
        idx = np.arange(0, int(f["metadata/frames"][()]), stride)
        state = {arm: f[f"state/{arm}_arm_joint_states"][:][idx] for arm in ARMS}
        state_grip = {arm: f[f"state/{arm}_ee_joint_states"][:, 0][idx] for arm in ARMS}
        action = {arm: f[f"action/{arm}_arm_joint_states"][:][idx] for arm in ARMS}
        action_grip = {arm: f[f"action/{arm}_ee_joint_states"][:, 0][idx] for arm in ARMS}
        n = len(idx)
        starts = list(range(0, n, chunk))
        jpegs = {cam: [f[f"vision/{key}/colors"][int(idx[i])] for i in starts] for cam, key in CAMS}

    system = (f"Task: {instruction}\n"
              "Robot: dual-arm ARX X5 in the RoboDojo simulator (Isaac Sim), world frame in metres.\n"
              f"Each turn you receive the head, left_wrist and right_wrist images and the current state. Reply with "
              f"a JSON object {{\"actions\": [...]}} holding the next {chunk} control steps ({HZ} Hz): one 16-value row "
              "per step, [left x, y, z, qw, qx, qy, qz, gripper_open, right x, y, z, qw, qx, qy, qz, gripper_open], "
              "where x/y/z/q is the target grasp-point pose and gripper_open is the gripper opening command "
              "(1 open, lower values close).")
    messages = [{"role": "system", "content": system}]
    supervise = []
    for ti, k in enumerate(starts):
        blocks = []
        for cam, _ in CAMS:
            rgb = cv2.imdecode(np.frombuffer(jpegs[cam][ti], np.uint8), cv2.IMREAD_COLOR)
            path = frame_dir / f"{ti:03d}_{cam}.jpg"
            Image.fromarray(rgb).save(path, quality=88)
            blocks.append({"type": "image", "image": str(path.relative_to(staging))})
        st = {}
        for arm in ARMS:
            pose = eef(chains[arm], state[arm][k])
            st[f"{arm}_eef_pos_m"] = [r4(v) for v in pose[:3]]
            st[f"{arm}_eef_quat_wxyz"] = [r4(v) for v in pose[3:]]
            st[f"{arm}_gripper_open"] = r4(state_grip[arm][k])
            st[f"{arm}_joints_rad"] = [r4(v) for v in state[arm][k]]
        blocks.append({"type": "text", "text": f"Step {k} ({k / HZ:.2f}s)\nCamera order: [head, left_wrist, right_wrist]\n"
                                               f"State: {json.dumps(st)}"})
        messages.append({"role": "user", "content": blocks})
        rows = []
        for i in range(k, min(k + chunk, n)):
            row = []
            for arm in ARMS:
                row += [r4(v) for v in eef(chains[arm], action[arm][i])] + [r4(action_grip[arm][i])]
            rows.append(row)
        supervise.append(len(messages))
        messages.append({"role": "assistant", "content": json.dumps({"actions": rows})})
    meta = {
        "episode_id": uid,
        "benchmark": d["benchmark"],
        "suite_or_task": task,
        "task_family": d["family"],
        "layout_id": f"{d['env_cfg']}/seed{seed}/{task}_{layout}",
        "split": "train",
        "success": True,
        "success_evidence": "RoboDojo task scorer gave full marks (get_score); episodes are saved only on success",
        "instruction": instruction,
        "primary_arm": d["arm"],
        "moving_arms": [arm for arm in ARMS if np.ptp(action[arm], axis=0).max() > 0.05],
        "env_cfg": d["env_cfg"],
        "source": "scripted expert demonstration (planner)",
        "source_frequency_hz": source_hz,
        "control_frequency_hz": HZ,
        "steps": n,
        "chunk_steps": chunk,
    }
    return {"uid": uid, "messages": messages, "supervise": supervise, "meta": meta}


def contract(chunk: int) -> dict:
    cams = [{"id": c, "role": "external_third_person" if c == "head" else "eye_in_hand", "resolution": [640, 480]}
            for c, _ in CAMS]
    fields, acts = [], []
    for arm in ARMS:
        fields += [
            {"name": f"{arm}_eef_pos_m", "shape": [3], "unit": "m",
             "description": f"{arm} grasp point (0.145 m past link6) from forward kinematics of the measured joints"},
            {"name": f"{arm}_eef_quat_wxyz", "shape": [4], "unit": "quaternion_wxyz",
             "description": f"{arm} grasp-point orientation (link6 frame)"},
            {"name": f"{arm}_gripper_open", "shape": [1], "unit": "normalized_0_to_1",
             "description": "measured gripper joint, 1 open"},
            {"name": f"{arm}_joints_rad", "shape": [6], "unit": "rad", "description": f"{arm} measured arm joints"},
        ]
        acts += [
            {"name": f"{arm}_eef_target_pos_m", "shape": [3], "unit": "m",
             "description": "forward kinematics of the commanded joints (grasp point)"},
            {"name": f"{arm}_eef_target_quat_wxyz", "shape": [4], "unit": "quaternion_wxyz"},
            {"name": f"{arm}_gripper_open_cmd", "shape": [1], "unit": "normalized_0_to_1",
             "description": "commanded gripper opening, 1 open"},
        ]
    return {
        "schema_version": "sharerua.contract.v1",
        "embodiment": "dual_arm_arx_x5",
        "execution_paradigm": "direct_action",
        "control_frequency_hz": HZ,
        "cameras": cams,
        "state_spec": {"coordinate_frame": "robodojo_world", "fields": fields},
        "action_spec": {"control_mode": "absolute_eef_pose_chunk", "coordinate_frame": "robodojo_world",
                        "horizon_steps_per_turn": chunk, "fields": acts,
                        "description": "An actions list in time order, one row per control step; the fields describe "
                                       "one row in this order. The last chunk may be shorter. No padding."},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=Path.home() / "Code/RoboDojo/data")
    p.add_argument("--source", choices=sorted(SOURCES), default="fluid")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    staging = args.out.resolve()
    (staging / "frames").mkdir(parents=True, exist_ok=True)
    eps = episodes(args.data_root, args.source)
    if args.limit:
        eps = eps[: args.limit]
    with ProcessPoolExecutor(args.workers) as pool, (staging / "rollouts.jsonl").open("w") as fh:
        for row in pool.map(convert, [(d, staging, args.chunk) for d in eps]):
            fh.write(json.dumps(row) + "\n")
    (staging / "contract.json").write_text(json.dumps(contract(args.chunk), indent=2))
    print(json.dumps({"source": args.source, "episodes": len(eps)}))


if __name__ == "__main__":
    main()
