"""Convert the reviewed Stack Blocks rollout export with av, numpy and Pillow.

Run python converter.py SOURCE --out staging [--limit 3]. Keep the accompanying
submission.json and contract.json in staging for ShareRUA validation.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np

CAMERAS = ["left_wrist_camera", "right_wrist_camera", "front_camera"]
# The terminal-frame review applies only to this particular set of videos.
CHECKSUM_LIST = "6028d40348671f7b26891cf4dab11282c19559f5ce2b211642b2fab1706a63dc"
MANIFEST = "31c152a45ebed2266439b861bbc8a25b5a122076c29ab1d3f3dfa3bc6a4322af"


def check_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Source changed, review required for {path}")


def read_frame(container, ref):
    stream = container.streams.video[0]
    index = ref["frame_index"]
    if round(ref["timestamp"] * 50) != index or stream.average_rate != 50:
        raise ValueError("Unexpected timestamp or frame rate")
    container.seek(round(index / 50 / stream.time_base), stream=stream)
    for frame in container.decode(stream):
        actual = round(frame.pts * stream.time_base * 50)
        if actual < index:
            continue
        if actual == index and (frame.width, frame.height) == (640, 480):
            return frame.to_image()
        break
    raise ValueError(f"Missing frame {index} in {ref['path']}")


def layout(image):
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


def named(vector, prefix=""):
    if len(vector) != 16:
        raise ValueError("Expected two Cartesian poses and two grippers")
    v = [x if x else 0.0 for x in vector]
    obj = {}
    for side, i in (("left", 0), ("right", 8)):
        obj[prefix + side + "_eef_pos_m"] = v[i:i+3]
        obj[prefix + side + "_eef_quat_xyzw"] = v[i+3:i+7]
        obj[prefix + side + "_gripper_open"] = v[i+7:i+8]
    return json.dumps(obj, allow_nan=False)


def convert(root, dest, entry, checksums):
    source = json.loads((root / entry["path"]).read_text())
    uid = source["rollout_id"]
    steps = source["steps"]
    selected = [s for s in steps if s["is_keyframe"]]
    if (uid != f"stack_blocks_{entry['episode_index']:06d}" or len(steps) != entry["num_steps"]
            or len(selected) != entry["annotated_keyframes"] or not all(s["cot"] for s in selected)):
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
            if name == "front_camera":
                setup, centers = layout(read_frame(video, first))
            for s, blocks in zip(selected, images):
                ref = s["observation"]["image"][name]
                t = s["step_index"]
                if ref["path"] != path or ref["frame_index"] != first["frame_index"] + t:
                    raise ValueError(f"Camera offset mismatch {uid} {t}")
                target = folder / f"{t:05d}_{name}.jpg"
                read_frame(video, ref).save(target, quality=90)
                blocks.append({"type": "image", "image": target.relative_to(dest).as_posix()})
    messages = [{"role": "system", "content": (
        "Task: stack blocks. At each sampled observation, explain the next move inside "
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
    meta = dict(episode_id=uid, benchmark="real_bimanual", suite_or_task="stack_blocks",
                layout_id=setup, initial_block_centers_px=centers, split="train",
                success=True, outcome_tier="success_complete",
                success_evidence="Visual review of the final front frame shows all three blocks stacked and released.",
                source_num_steps=len(steps), source_step_indices=[s["step_index"] for s in selected])
    return dict(uid=uid, messages=messages, supervise=supervise, meta=meta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    root = args.source
    check_file(root / "manifest.json", MANIFEST)
    check_file(root / "video_checksums.json", CHECKSUM_LIST)
    manifest = json.loads((root / "manifest.json").read_text())
    checksums = json.loads((root / "video_checksums.json").read_text())
    entries = manifest["rollouts"][:args.limit]
    if not entries or manifest["image_order"] != CAMERAS:
        raise ValueError("No episodes selected or wrong camera order")
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda path: check_file(root / path, checksums[path]), checksums))
        temp = args.out / "rollouts.jsonl.tmp"
        with temp.open("w", encoding="utf-8") as stream:
            for row in pool.map(lambda item: convert(root, args.out, item, checksums), entries):
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(args.out / "rollouts.jsonl")
    print(f"Converted {len(entries)} episodes")


if __name__ == "__main__":
    main()
