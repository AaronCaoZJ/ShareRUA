"""Generate the self-contained 2-episode ShareRUA reference example (minimal_cup_place)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import zlib


def make_png_rgb(width: int, height: int, pixels_rgb_bytes: bytes) -> bytes:
    """Pure-Python PNG encoder so this example works even without Pillow."""
    raw_rows = bytearray()
    stride = width * 3
    for y in range(height):
        raw_rows.append(0)
        raw_rows.extend(pixels_rgb_bytes[y * stride : (y + 1) * stride])

    def chunk(tag: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(tag + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def draw_scene(
    cam: str,
    gripper_xy: tuple[float, float],
    cup_xy: tuple[float, float],
    plate_xy: tuple[float, float],
    closed: bool,
    width: int = 320,
    height: int = 240,
) -> bytes:
    buf = bytearray(width * height * 3)

    def set_px(x: int, y: int, r: int, g: int, b: int) -> None:
        if 0 <= x < width and 0 <= y < height:
            idx = (y * width + x) * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

    def fill_rect(x0: int, y0: int, x1: int, y1: int, r: int, g: int, b: int) -> None:
        for yy in range(max(0, y0), min(height, y1)):
            for xx in range(max(0, x0), min(width, x1)):
                set_px(xx, yy, r, g, b)

    def fill_circle(cx: int, cy: int, rad: int, r: int, g: int, b: int) -> None:
        r2 = rad * rad
        for yy in range(max(0, cy - rad), min(height, cy + rad + 1)):
            for xx in range(max(0, cx - rad), min(width, cx + rad + 1)):
                if (xx - cx) ** 2 + (yy - cy) ** 2 <= r2:
                    set_px(xx, yy, r, g, b)

    if cam == "agentview":
        # Background wall + wooden tabletop
        fill_rect(0, 0, width, 92, 232, 238, 248)
        fill_rect(0, 92, width, height, 219, 198, 170)
        fill_rect(0, 90, width, 94, 180, 160, 135)

        px, py = int(plate_xy[0] * width), int(plate_xy[1] * height)
        fill_circle(px, py, 32, 34, 139, 94)
        fill_circle(px, py, 24, 187, 247, 208)

        cx, cy = int(cup_xy[0] * width), int(cup_xy[1] * height)
        fill_rect(cx - 14, cy - 18, cx + 14, cy + 16, 234, 88, 12)
        fill_rect(cx - 11, cy - 16, cx + 11, cy - 11, 253, 186, 116)

        gx, gy = int(gripper_xy[0] * width), int(gripper_xy[1] * height)
        fill_rect(gx - 6, 0, gx + 6, gy - 16, 51, 65, 85)
        fill_rect(gx - 22, gy - 18, gx + 22, gy - 10, 71, 85, 105)
        gap = 12 if closed else 21
        fill_rect(gx - gap - 5, gy - 10, gx - gap, gy + 16, 30, 41, 59)
        fill_rect(gx + gap, gy - 10, gx + gap + 5, gy + 16, 30, 41, 59)
    else:
        # Wrist eye-in-hand overhead view centered on gripper
        fill_rect(0, 0, width, height, 214, 193, 165)
        dx_plate = int((plate_xy[0] - gripper_xy[0]) * width * 1.35 + width // 2)
        dy_plate = int((plate_xy[1] - gripper_xy[1]) * height * 1.35 + height // 2 + 12)
        fill_circle(dx_plate, dy_plate, 42, 34, 139, 94)
        fill_circle(dx_plate, dy_plate, 32, 187, 247, 208)

        dx_cup = int((cup_xy[0] - gripper_xy[0]) * width * 1.35 + width // 2)
        dy_cup = int((cup_xy[1] - gripper_xy[1]) * height * 1.35 + height // 2 + 12)
        fill_circle(dx_cup, dy_cup, 22, 234, 88, 12)
        fill_circle(dx_cup, dy_cup, 15, 251, 146, 60)

        gap = 28 if closed else 52
        fill_rect(width // 2 - gap - 14, height - 48, width // 2 - gap, height, 30, 41, 59)
        fill_rect(width // 2 + gap, height - 48, width // 2 + gap + 14, height, 30, 41, 59)

    return make_png_rgb(width, height, bytes(buf))


def build_example(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"

    contract = {
        "schema_version": "sharerua.contract.v1",
        "embodiment": "franka_panda_single_arm",
        "control_frequency_hz": 20.0,
        "cameras": [
            {"id": "agentview", "role": "external_third_person", "resolution": [320, 240]},
            {"id": "wrist", "role": "eye_in_hand", "resolution": [320, 240]},
        ],
        "state_spec": {
            "coordinate_frame": "robot_base",
            "fields": [
                {"name": "eef_pos_m", "shape": [3], "unit": "m", "description": "End-effector XYZ in base frame"},
                {"name": "eef_quat_xyzw", "shape": [4], "unit": "quaternion_xyzw", "description": "End-effector orientation (x,y,z,w)"},
                {"name": "gripper_open", "shape": [1], "unit": "normalized_0_to_1", "description": "1.0 open, 0.0 closed"},
            ],
        },
        "action_spec": {
            "control_mode": "delta_eef_pose",
            "coordinate_frame": "robot_base",
            "horizon_steps_per_turn": 1,
            "fields": [
                {"name": "eef_delta_m", "shape": [3], "unit": "m", "description": "Cartesian translation delta in base frame"},
                {"name": "eef_rot_axis_angle_rad", "shape": [3], "unit": "rad", "description": "Axis-angle orientation delta"},
                {"name": "gripper_cmd", "shape": [1], "unit": "discrete_-1_or_1", "description": "-1.0000 open, +1.0000 close"},
            ],
        },
    }
    (out_dir / "contract.json").write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")

    submission = {
        "schema_version": "sharerua.submission.v1",
        "slug": "example_cup_place",
        "title": "Minimal Cup-to-Plate Reference Example",
        "summary": "Built-in 2-episode multi-turn reference dataset demonstrating ShareRUA's physical contract, user/assistant boundary, and offline trajectory preview.",
        "benchmark_id": "libero",
        "source_track": "offline_demo_converted",
        "cot_source": "retrospective_synthetic",
        "training_eligible": False,
        "is_example": True,
        "review_html_path": "examples/minimal_cup_place/example-minimal-cup-place.html",
        "contributors": [
            {"name": "ShareRUA Maintainers", "github": "rua-index", "affiliation": "StarVLA Community"}
        ],
        "hf_dataset_id": "shareRUA/example-minimal-cup-place",
        "license": "MIT",
        "holdout_verified": True,
        "holdout_statement": "Synthetic 2-episode reference fixture; marked is_example=true and training_eligible=false.",
        "submitted_at": "2026-12-09",
        "dataset_meta": {
            "data_origin": "scripted_demo",
            "harness": "synthetic fixture",
            "policy_or_agent": "scripted keyframes",
            "environment": "synthetic tabletop",
            "task_families": ["pick_and_place"],
            "success_filter": "success_only",
            "collection_period": "2026-12",
            "language": "en",
        },
    }
    (out_dir / "submission.json").write_text(json.dumps(submission, indent=2) + "\n", encoding="utf-8")

    specs = [
        (
            "example_cup_place_ep0001",
            "Pick up the orange cup and place it onto the green plate.",
            (0.32, 0.68),
            (0.72, 0.68),
        ),
        (
            "example_cup_place_ep0002",
            "Move the orange cup from the right side of the table onto the left green plate.",
            (0.70, 0.66),
            (0.28, 0.67),
        ),
    ]

    rollouts = []
    for ep_idx, (uid, instruction, cup_start, plate_pos) in enumerate(specs, 1):
        ep_folder = f"ep{ep_idx:04d}"
        (frames_dir / ep_folder).mkdir(parents=True, exist_ok=True)
        dx_dir = 1.0 if plate_pos[0] > cup_start[0] else -1.0

        keyframes = [
            {
                "step": 18,
                "time": 0.90,
                "gripper_xy": (cup_start[0] - 0.04 * dx_dir, cup_start[1] - 0.22),
                "cup_xy": cup_start,
                "closed": False,
                "state": {
                    "eef_pos_m": [round(cup_start[0], 4), -0.1200, 0.2150],
                    "eef_quat_xyzw": [1.0000, 0.0000, 0.0000, 0.0000],
                    "gripper_open": 1.0000,
                },
                "think": (
                    "Both agentview and wrist cameras show the open gripper hovering slightly offset from the orange cup rim, "
                    "while the green target plate rests clear across the table. Descend toward the cup body and align laterally "
                    "while keeping the fingers open for a clean pre-grasp."
                ),
                "action": {
                    "eef_delta_m": [round(0.0350 * dx_dir, 4), 0.0000, -0.0850],
                    "eef_rot_axis_angle_rad": [0.0000, 0.0000, 0.0000],
                    "gripper_cmd": -1.0000,
                },
            },
            {
                "step": 46,
                "time": 2.30,
                "gripper_xy": (cup_start[0], cup_start[1] - 0.04),
                "cup_xy": cup_start,
                "closed": True,
                "state": {
                    "eef_pos_m": [round(cup_start[0] + 0.035 * dx_dir, 4), -0.1200, 0.1300],
                    "eef_quat_xyzw": [1.0000, 0.0000, 0.0000, 0.0000],
                    "gripper_open": 0.2400,
                },
                "think": (
                    "The wrist view confirms the orange cup is centered between both gripper fingers at table height. "
                    "Maintain positive gripper closure and command an upward plus lateral translation toward the green plate "
                    "so the cup clears the table surface during transport."
                ),
                "action": {
                    "eef_delta_m": [round(0.1800 * dx_dir, 4), 0.0000, 0.1100],
                    "eef_rot_axis_angle_rad": [0.0000, 0.0000, 0.0000],
                    "gripper_cmd": 1.0000,
                },
            },
            {
                "step": 84,
                "time": 4.20,
                "gripper_xy": (plate_pos[0], plate_pos[1] - 0.07),
                "cup_xy": (plate_pos[0], plate_pos[1] - 0.03),
                "closed": False,
                "state": {
                    "eef_pos_m": [round(plate_pos[0], 4), -0.1200, 0.1450],
                    "eef_quat_xyzw": [1.0000, 0.0000, 0.0000, 0.0000],
                    "gripper_open": 0.2200,
                },
                "think": (
                    "The transported orange cup is now aligned directly over the center of the green plate in both camera views "
                    "at low clearance. Lower slightly and command the gripper open (-1.0000) to settle and release the cup onto the plate."
                ),
                "action": {
                    "eef_delta_m": [0.0000, 0.0000, -0.0250],
                    "eef_rot_axis_angle_rad": [0.0000, 0.0000, 0.0000],
                    "gripper_cmd": -1.0000,
                },
            },
        ]

        messages = [
            {
                "role": "system",
                "content": (
                    f"Task: {instruction}\n"
                    "Action protocol: Output <think>...</think> grounded in [agentview, wrist] observations and base-frame state, "
                    "followed by a JSON delta EEF command."
                ),
            }
        ]
        supervise = []
        for t_idx, kf in enumerate(keyframes):
            rel_agent = f"frames/{ep_folder}/t{t_idx:02d}_agentview.png"
            rel_wrist = f"frames/{ep_folder}/t{t_idx:02d}_wrist.png"
            (out_dir / rel_agent).write_bytes(
                draw_scene("agentview", kf["gripper_xy"], kf["cup_xy"], plate_pos, kf["closed"])
            )
            (out_dir / rel_wrist).write_bytes(
                draw_scene("wrist", kf["gripper_xy"], kf["cup_xy"], plate_pos, kf["closed"])
            )

            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": rel_agent},
                        {"type": "image", "image": rel_wrist},
                        {
                            "type": "text",
                            "text": (
                                f"Keyframe step {kf['step']} ({kf['time']:.2f}s) · Cameras: [agentview, wrist]\n"
                                f"State: {json.dumps(kf['state'])}"
                            ),
                        },
                    ],
                }
            )
            supervise.append(len(messages))
            messages.append(
                {
                    "role": "assistant",
                    "content": f"<think>{kf['think']}</think>\n{json.dumps(kf['action'])}",
                }
            )

        rollouts.append(
            {
                "uid": uid,
                "messages": messages,
                "supervise": supervise,
                "meta": {
                    "episode_id": ep_folder,
                    "benchmark": "libero",
                    "suite_or_task": instruction,
                    "success": True,
                    "success_evidence": "cup_on_plate == True at step 90",
                    "num_turns": len(keyframes),
                },
            }
        )

    with (out_dir / "rollouts.jsonl").open("w", encoding="utf-8") as f:
        for row in rollouts:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    build_example(Path(__file__).resolve().parent)
    print("Generated minimal_cup_place example.")
