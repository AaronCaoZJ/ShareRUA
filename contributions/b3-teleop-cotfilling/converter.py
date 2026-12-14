"""Package the three reviewed SmartMore B3 exports using av, numpy and Pillow.

Run python converter.py ROLLOUT_DATA --out staging [--limit 3].
The input directory holds stack_blocks, pour_tea and thread_zip_tie.
The optional limit applies per task. Copy contract.json and submission.json
to staging for full ShareRUA validation.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import av
import numpy as np

CAMERAS = ["left_wrist_camera", "right_wrist_camera", "front_camera"]
# Outcome labels are contributor attestations for these specific exports.
SOURCES = {
    "stack_blocks": ("31c152a45ebed2266439b861bbc8a25b5a122076c29ab1d3f3dfa3bc6a4322af",
                     "6028d40348671f7b26891cf4dab11282c19559f5ce2b211642b2fab1706a63dc"),
    "pour_tea": ("24919803fe8e479d07efb34707344cc009c7932b49e08d752703d2a9f5e8e69a",
                 "75050244275f5763e42b617fa209c3fc561a85e647dd3ff9e69b95c0d3d1678d"),
    "thread_zip_tie": ("fc4161530e19f68ca4555f2b0e6d9670dcec0660adedf33c76234c57395b65ed",
                       "867548e85200bbc90e56d7f04a34be6cc67929cd00bb020d52fb819c3c723cbe"),
}


def check_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Source changed, review required for {path}")


def read_frame(container, ref, size):
    stream = container.streams.video[0]
    index = ref["frame_index"]
    if round(ref["timestamp"] * 50) != index or stream.average_rate != 50:
        raise ValueError("Unexpected timestamp or frame rate")
    container.seek(round(index / 50 / stream.time_base), stream=stream)
    for frame in container.decode(stream):
        actual = round(frame.pts * stream.time_base * 50)
        if actual < index:
            continue
        if actual == index and (frame.width, frame.height) == size:
            return frame.to_image()
        break
    raise ValueError(f"Missing frame {index} in {ref['path']}")


def block_layout(image):
    # Estimate each colored block center within the tabletop, excluding the bin.
    r, g, b = np.asarray(image, dtype=np.int16)[210:365, 75:570].transpose(2, 0, 1)
    masks = {"r": (r-g > 40) & (r-b > 40), "g": (g-r > 15) & (g-b > 15),
             "b": (b-r > 45) & (b-g > 14)}
    xy = {}
    for color, mask in masks.items():
        y, x = np.where(mask)
        if len(x) < 60:
            raise ValueError(f"Missing block {color}")
        xy[color] = [int(np.median(x)) + 75, int(np.median(y)) + 210]
    orders = ["".join(sorted(xy, key=lambda c: xy[c][axis])) for axis in (0, 1)]
    return f"table_x_{orders[0]}_y_{orders[1]}", xy


def marker(image, task):
    rgb = np.asarray(image, dtype=np.int16)
    if task == 'pour_tea':
        r, g, b = rgb[110:450, 150:575].transpose(2, 0, 1)
        y, x = np.where((r - b > 19) & (r > 130) & (r - g < 36))
        return int(np.median(x)) + 150, int(np.median(y)) + 110
    r, g, b = rgb[125:565, 670:1110].transpose(2, 0, 1)
    y, x = np.where((b - r > 26) & (b - g > 12))
    return int(np.median(x)) + 670, int(np.median(y)) + 125


def layout(image, task):
    if task == "stack_blocks":
        return block_layout(image)
    # Approximate placement by the median of cup or blue tie pixels in an ROI.
    x, y = marker(image, task)
    label = "cups" if task == "pour_tea" else "ties"
    return f"{label}_x{x//16}_y{y//16}", {label: [x, y]}


def fixed(number):
    rounded = Decimal(str(number)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    if not rounded.is_finite():
        raise ValueError("Nonfinite control value")
    return format(rounded, ".4f") if rounded else "0.0000"


def named(vector, prefix=""):
    if len(vector) != 16:
        raise ValueError("Expected two Cartesian poses and two grippers")
    v = [x if x else 0.0 for x in vector]
    obj = {}
    for side, i in (("left", 0), ("right", 8)):
        obj[prefix + side + "_eef_pos_m"] = v[i:i+3]
        obj[prefix + side + "_eef_quat_xyzw"] = v[i+3:i+7]
        obj[prefix + side + "_gripper_open"] = v[i+7:i+8]
    fields = [f'"{key}": [' + ", ".join(map(fixed, values)) + "]" for key, values in obj.items()]
    return "{" + ", ".join(fields) + "}"


def convert(root, dest, entry, checksums):
    task = root.name
    if "sha256" in entry:
        check_file(root / entry["path"], entry["sha256"])
    source = json.loads((root / entry["path"]).read_text())
    uid = source["rollout_id"]
    steps = source["steps"]
    selected = [s for s in steps if s["is_keyframe"]]
    if (uid != f"{task}_{entry['episode_index']:06d}" or len(steps) != entry.get("num_steps", entry.get("steps"))
            or len(selected) != entry.get("annotated_keyframes", entry.get("keyframes")) or not all(s["cot"] for s in selected)):
        raise ValueError(f"Unexpected source data in {entry['path']}")
    folder = dest / "frames" / uid
    folder.mkdir(parents=True, exist_ok=True)
    images = [[] for s in selected]
    for name in CAMERAS:
        first = steps[0]["observation"]["image"][name]
        path = first["path"]
        if path not in checksums:
            raise ValueError(path)
        with av.open(str(root / path)) as video:
            video.streams.video[0].thread_count = 1
            size = (1280, 720) if name == "front_camera" and task != "stack_blocks" else (640, 480)
            if name == "front_camera":
                setup, centers = layout(read_frame(video, first, size), task)
            for s, blocks in zip(selected, images):
                ref = s["observation"]["image"][name]
                t = s["step_index"]
                if ref["path"] != path or ref["frame_index"] != first["frame_index"] + t:
                    raise ValueError(f"Camera offset mismatch {uid} {t}")
                target = folder / f"{t:05d}_{name}.jpg"
                read_frame(video, ref, size).save(target, quality=90)
                blocks.append({"type": "image", "image": target.relative_to(dest).as_posix()})
    messages = [{"role": "system", "content": (
        f"Task: {source['task_instruction']}. At each sampled observation, explain the next move inside "
        "<think>...</think> and give one JSON command with absolute end-effector positions "
        "in robot base coordinates (meters), xyzw quaternions and gripper openings "
        "(0 closed, 1 open) for both arms. Prefix the state field names with target_.")}]
    supervise = []
    for s, blocks in zip(selected, images):
        text = (f"Step {s['step_index']} ({s['timestamp']:.2f}s)\nCamera order: {', '.join(CAMERAS)}"
                f"\nState: {named(s['observation']['state'])}")
        messages.append({"role": "user", "content": blocks + [{"type": "text", "text": text}]})
        supervise.append(len(messages))
        messages.append({"role": "assistant", "content":
                         f"<think>{s['cot']}</think>\n{named(s['action'], 'target_')}"})
    meta = dict(episode_id=uid, benchmark="real_bimanual", suite_or_task=task,
                layout_id=setup, initial_markers_px=centers, split="train",
                success=True, outcome_tier="success_complete",
                success_evidence="Contributor confirmed successful completion of all 306 teleoperated episodes.",
                source_num_steps=len(steps), source_step_indices=[s["step_index"] for s in selected])
    return dict(uid=uid, messages=messages, supervise=supervise, meta=meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    temp = args.out / "rollouts.jsonl.tmp"
    with ThreadPoolExecutor(args.workers) as pool, temp.open("w", encoding="utf-8") as stream:
        for task, (manifest_sha, checksums_sha) in SOURCES.items():
            root = args.source / task
            check_file(root / "manifest.json", manifest_sha)
            hashes = root / ("video_checksums.json" if task == "stack_blocks" else "checksums.json")
            check_file(hashes, checksums_sha)
            manifest = json.loads((root / "manifest.json").read_text())
            checksums = json.loads(hashes.read_text())
            entries = manifest["rollouts"][:args.limit]
            if not entries or manifest.get("image_order", manifest.get("cameras")) != CAMERAS:
                raise ValueError("No episodes selected or wrong camera order")
            videos = [path for path in checksums if path.endswith(".mp4")]
            list(pool.map(lambda path: check_file(root / path, checksums[path]), videos))
            for row in pool.map(lambda item: convert(root, args.out, item, checksums), entries):
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            print(f"Converted {task}: {len(entries)} episodes", flush=True)
    temp.replace(args.out / "rollouts.jsonl")


if __name__ == "__main__":
    main()
