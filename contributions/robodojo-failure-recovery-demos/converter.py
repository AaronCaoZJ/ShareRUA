"""Convert RoboDojo failure-recovery demonstrations (HDF5 + priv.npz) into ShareRUA rollouts.jsonl.

    python converter.py --source <recovery_demo_root> --out staging [--limit 3] [--workers 8]

Source: a scripted expert on RoboDojo atomic tasks (t03_a_place_target, t12_a_stack_two; arx_x5,
train seed 91) is perturbed (place/grasp offset, knock, early release, high drop, far carry) so that
the episode goes wrong. The failure start t_fail of each such rollout is computed from simulator
state. A recovery branch replays the rollout's actions up to a fork anchor (t_fail - 10, t_fail or
t_fail + 10 steps); from there the unperturbed expert takes over: it sets the object down, returns
home, re-plans from the scene as it is and completes the task.

Per episode: one turn every --chunk control steps (25 Hz), with a turn boundary exactly at the fork
anchor. The user turn carries the three cameras and the decision-time state; the assistant turn the
next commanded steps as world-frame grasp-point EEF targets (forward kinematics of the commanded
joints, ARX X5 URDF from Fast-RUA rua_harness, grasp point 0.145 m past link6) plus the gripper
opening command. Turns before the anchor replay the perturbed expert: they stay in the episode as
context (annotated perturbed_prefix) and are left out of supervise. Turns from the anchor on are
supervised. Only successful branches are kept, at most --per-layout per layout.

The HDF5 JPEGs were encoded from RGB arrays by OpenCV (metadata jpeg_channel_order=rgb_as_is), so a
plain OpenCV decode returns RGB; frames are re-encoded as true-color JPEG.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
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
TASKS = ("t03_a_place_target", "t12_a_stack_two")
HZ = 25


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


def select(source: Path, per_layout: int) -> list[dict]:
    """Successful recovery branches, at most per_layout per layout.

    Every fork pair has the failure start t_fail of its source rollout and the anchor where the
    unperturbed expert took over (t_fail - 10, t_fail or t_fail + 10 steps). Picks go round the
    perturbation names of a layout (starting at a different name per layout), and within a name
    prefer the latest takeover: after the failure start, then at it, then before it."""
    chosen = []
    for task in TASKS:
        t_fail = {}
        for line in (source / "forks" / task / "pairs.jsonl").read_text().splitlines():
            pair = json.loads(line)
            if pair.get("kind") == "pair":
                for rec in pair["recovery"]:
                    t_fail[f"forks/{task}/{rec['path']}"] = int(pair["t_fail"])
        by_layout = defaultdict(lambda: defaultdict(list))
        for line in (source / "datasets" / task / "manifest.jsonl").read_text().splitlines():
            d = json.loads(line)
            if d["success"] and d["role"] == "recovery":
                d["t_fail"] = t_fail[d["path"]]
                by_layout[d["layout_id"]][d["perturb_name"]].append(d)
        for layout in sorted(by_layout):
            names = sorted(by_layout[layout])
            names = names[layout % len(names):] + names[: layout % len(names)]
            queues = {name: sorted(by_layout[layout][name], key=lambda d: (-(d["anchor"] - d["t_fail"]), d["path"]))
                      for name in names}
            picks = []
            while len(picks) < per_layout and any(queues.values()):
                for name in names:
                    if queues[name] and len(picks) < per_layout:
                        picks.append(queues[name].pop(0))
            chosen += picks
    return chosen


def convert(job) -> dict:
    d, source, staging, chunk = job
    task, layout = d["task"], d["layout_id"]
    stem = Path(d["path"]).stem
    uid = f"recovery_{task}_l{layout:03d}_{d['perturb_name']}_{stem}"
    frame_dir = staging / "frames" / uid
    frame_dir.mkdir(parents=True, exist_ok=True)
    chains = {arm: ArmChain.for_arm(arm) for arm in ARMS}
    with h5py.File(source / d["path"]) as f:
        assert f["metadata/jpeg_channel_order"][()].decode() == "rgb_as_is"
        seed = int(f["metadata/seed"][()])
        instruction = f["instruction"][()].decode()
        n = int(f["metadata/frames"][()])
        state = {arm: f[f"state/{arm}_arm_joint_states"][:] for arm in ARMS}
        state_grip = {arm: f[f"state/{arm}_ee_joint_states"][:, 0] for arm in ARMS}
        action = {arm: f[f"action/{arm}_arm_joint_states"][:] for arm in ARMS}
        action_grip = {arm: f[f"action/{arm}_ee_joint_states"][:, 0] for arm in ARMS}
        anchor, t_fail = int(d["anchor"]), int(d["t_fail"])
        # a turn starts exactly at the fork anchor, so the takeover is decided from the anchor observation
        starts = list(range(0, anchor, chunk)) + list(range(anchor, n, chunk))
        ends = starts[1:] + [n]
        jpegs = {cam: [f[f"vision/{key}/colors"][i] for i in starts] for cam, key in CAMS}
    priv = np.load(source / d["priv"])
    stage = priv["stage"]
    below = np.nonzero(stage < stage.max())[0]
    done = int(below[-1]) + 1 if len(below) else 0  # the final stage is reached for good from this step on
    offset = anchor - t_fail
    recovery_type = ("takeover_after_failure_start" if offset > 0 else
                     "takeover_at_failure_start" if offset == 0 else "takeover_before_failure_start")

    system = (f"Task: {instruction}\n"
              "Robot: dual-arm ARX X5 in the RoboDojo simulator (Isaac Sim), world frame in metres.\n"
              f"Each turn you receive the head, left_wrist and right_wrist images and the current state. Reply with "
              f"a JSON object {{\"actions\": [...]}} holding the next control steps (up to {chunk}, {HZ} Hz): one 16-value row "
              "per step, [left x, y, z, qw, qx, qy, qz, gripper_open, right x, y, z, qw, qx, qy, qz, gripper_open], "
              "where x/y/z/q is the target grasp-point pose and gripper_open is the gripper opening command "
              "(1 open, lower values close).")
    messages = [{"role": "system", "content": system}]
    supervise, annotations = [], []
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
        for i in range(k, ends[ti]):
            row = []
            for arm in ARMS:
                row += [r4(v) for v in eef(chains[arm], action[arm][i])] + [r4(action_grip[arm][i])]
            rows.append(row)
        idx = len(messages)
        messages.append({"role": "assistant", "content": json.dumps({"actions": rows})})
        if k < anchor:  # replay of the perturbed expert: context, not a decision to imitate
            annotations.append({"msg_idx": idx, "kind": "perturbed_prefix"})
            continue
        supervise.append(idx)
        if k <= done:
            annotations.append({"msg_idx": idx, "kind": "error_recovery" if offset >= 0 else "corrective_replan"})
    meta = {
        "episode_id": uid,
        "benchmark": "robodojo",
        "suite_or_task": task,
        "layout_id": f"arx_x5/seed{seed}/{task}_{layout}",
        "split": "train",
        "success": True,
        "success_evidence": f"simulator task stage is {int(stage.max())} (progress {float(priv['progress'].max()):.2f}) "
                            f"from step {done} to the end ({n} steps); final task check passed (manifest success=True)",
        "instruction": instruction,
        "source": "perturbed scripted expert replayed to a fork anchor, then the unperturbed expert takes over",
        "control_frequency_hz": HZ,
        "steps": n,
        "chunk_steps": chunk,
        "perturbation": {
            "kind": d["perturb"]["kind"], "params": d["perturb"]["params"], "name": d["perturb_name"],
            "recovery_level": d["level"], "pair_id": d["pair_id"],
            "failure_start_step": t_fail, "fork_anchor_step": anchor, "takeover_offset_steps": offset},
        "recovery_type": recovery_type,
        "supervised_from_step": anchor,
        "task_done_step": done,
        "recovered_from_failure": offset >= 0,
        "turn_annotations": annotations,
    }
    return {"uid": uid, "messages": messages, "supervise": supervise, "meta": meta}


def contract(chunk: int) -> dict:
    cams = [{"id": c, "role": "external_third_person" if c == "head" else "eye_in_hand", "resolution": [640, 480]}
            for c, _ in CAMS]
    fields = []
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
    acts = []
    for arm in ARMS:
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
                                       "one row in this order. The chunk that ends at the fork anchor and the last "
                                       "chunk may be shorter. No padding."},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, required=True, help="root with datasets/<task>/manifest.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--per-layout", type=int, default=10)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    staging = args.out.resolve()
    (staging / "frames").mkdir(parents=True, exist_ok=True)
    chosen = select(args.source, args.per_layout)
    if args.limit:
        chosen = chosen[: args.limit]
    jobs = [(d, args.source, staging, args.chunk) for d in chosen]
    with ProcessPoolExecutor(args.workers) as pool, (staging / "rollouts.jsonl").open("w") as fh:
        for row in pool.map(convert, jobs, chunksize=2):
            fh.write(json.dumps(row) + "\n")
    (staging / "contract.json").write_text(json.dumps(contract(args.chunk), indent=2))
    print(json.dumps({"episodes": len(chosen)}))


if __name__ == "__main__":
    main()
