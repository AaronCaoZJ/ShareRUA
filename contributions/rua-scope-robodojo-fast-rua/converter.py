"""Project verified Fast-RUA-SFT-Action-Reasoning windows to RoboDojo eval episodes.

Use the pinned upstream snapshot under its research and educational terms.
Pass the path of sources/fast-rua/reasoning.jsonl from the contribution's HF
revision as --index. Run --sample for the five review episodes. This reader
does not execute recorded programs or extract archive paths to disk.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

UPSTREAM = "zhide730/Fast-RUA-SFT-Action-Reasoning"
REVISION = "16bec275e11626d7cf916623af7e75ff7fb47cb0"
INDEX_SHA256 = "2304aad98b56d8691bc302a0cf9646052d307ddf373cec7a63ac38c58dd692fa"
REVIEW = (0, 12, 34, 72, 108)
ERROR = re.compile(
    r"error|exception|traceback|refus|reject|unreach|failed|denied|invalid|unsafe|"
    r"blocked|timeout|aborted|collision|out of (?:bounds|range)|did not reach|"
    r"cannot reach|not executed|not allowed|unable to|skipped|timed out", re.I
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read_last(source, group):
    """A final window contains the call history, including unsupervised retries."""
    item = group["decisions"][-1]
    split = group["upstream_split"]
    require(split in ("train", "val"), "Unknown upstream split")
    with (source / (split + ".jsonl")).open("rb") as f:
        f.seek(item["offset"])
        data = f.read(item["bytes"])
    require(digest(data) == item["sha256"], "Wrong snapshot or corrupt record")
    row = json.loads(data)
    meta = row["meta"]
    require(meta["benchmark"] == "robodojo" and meta["episode_success"] is True,
            "Expected a successful RoboDojo episode")
    require(meta["episode"] == group["episode"] and meta["task"] == group["task"]
            and meta["turn_index"] == item["turn"], "Wrong episode or turn")
    require(meta["layout"] == group["layout_id"] and meta["layout"] in range(5),
            "Only explicit evaluation layouts are eligible")
    return row


def convert(row, group):
    history = row["messages"]
    require(history[0]["role"] == "system" and history[1]["role"] == "user"
            and history[-1]["role"] == "assistant", "Unexpected window boundaries")
    initial = history[1]["content"]
    for index, camera in enumerate(("head", "left_wrist", "right_wrist")):
        require(camera + " at the start" in initial[1 + 2 * index]["text"]
                and initial[2 + 2 * index]["type"] == "image", "Unexpected camera order")

    calls, seen, messages, targets, pictures = [], set(), [], [], []
    selected = {item["turn"] for item in group["decisions"]}
    pending = None
    for turn in history[1:]:
        role = turn["role"]
        if role == "assistant":
            require(pending is None and len(turn["tool_calls"]) == 1, "Call count mismatch")
            action = turn["tool_calls"][0]
            fn = action["function"]
            require(fn["name"] == "python" and isinstance(fn["arguments"]["code"], str),
                    "Expected a Python program")
            require(action["id"] not in seen, "Repeated tool call")
            seen.add(action["id"])
            call_id = f"python_{len(calls):04d}"
            pending = (action["id"], call_id, len(messages), len(calls))
            calls.append(fn)
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": call_id, "type": "function", "function": fn}
            ]})
        elif role == "tool":
            require(pending and turn["tool_call_id"] == pending[0], "Unpaired receipt")
            text = turn["content"]
            require(isinstance(text, str) and turn.get("name", "python") == "python",
                    "Unexpected tool response")
            if pending[3] in selected and text.strip() and not ERROR.search(text):
                targets.append(pending[2])
            messages.append({"role": "tool", "name": "python",
                             "tool_call_id": pending[1], "content": text})
            pending = None
        else:
            require(role == "user" and pending is None, "Unexpected observation")
            blocks = []
            for block in turn["content"]:
                if block["type"] == "text":
                    blocks.append({"type": "text", "text": block["text"]})
                else:
                    name = block["image"]
                    require(block["type"] == "image"
                            and re.fullmatch(r"images/[0-9a-f]{64}\.jpg", name),
                            "Invalid image reference")
                    pictures.append(name)
                    blocks.append({"type": "image", "image": "frames/" + Path(name).name})
            if not messages:
                messages.append({"role": "user", "content": blocks})
            else:
                previous = messages[-1]
                require(previous["role"] == "tool" and isinstance(previous["content"], str)
                        and blocks[0]["text"] == "Pictures from robot.look() in this turn:",
                        "Cannot associate pictures with a tool receipt")
                prior_text = {"type": "text", "text": previous["content"]}
                previous["content"] = [prior_text, *blocks]

    require(pending and pending[3] == row["meta"]["turn_index"] and targets,
            "Incomplete history or no receipt-backed decisions")
    require(pictures == row["images"], "Observation order differs from the source")
    key = group["upstream_split"] + "/" + group["episode"]
    uid = "fast_rua_" + digest(key.encode())[:20]
    meta = {
        "episode_id": uid, "benchmark": "robodojo", "suite_or_task": group["task"],
        "layout_id": "layout_" + str(group["layout_id"]), "split": "eval",
        "training_eligible": False, "success": True,
        "success_evidence": "Pinned upstream meta.episode_success is true.",
        "source_dataset": UPSTREAM, "source_revision": REVISION,
        "source_episode": group["episode"], "source_split": group["upstream_split"],
        "source_row_sha256": group["decisions"][-1]["sha256"],
        "context_only_unindexed_turns": group["missing_before_last"],
        "terminal_receipt_available": False,
    }
    return {"uid": uid, "messages": messages, "tools": row["tools"],
            "supervise": targets, "meta": meta}, pictures


def copy_images(source, destination, names):
    remaining = set(names)
    destination.mkdir()
    # Verify bytes before writing only the content-addressed filenames we need.
    if (source / "images").is_dir():
        for name in sorted(remaining):
            if (source / name).is_file():
                data = (source / name).read_bytes()
                require(digest(data) == Path(name).stem, "Image SHA-256 mismatch")
                (destination / Path(name).name).write_bytes(data)
                remaining.remove(name)
    with ThreadPoolExecutor(max_workers=6) as writers:
        pending = []
        for shard in sorted((source / "images_shards").glob("*.tar")):
            if not remaining:
                break
            with tarfile.open(shard, mode="r:") as archive:
                for entry in archive:
                    if entry.name in remaining:
                        require(entry.isfile() and 0 < entry.size <= 32 * 1024 * 1024,
                                "Invalid image member")
                        with archive.extractfile(entry) as image:
                            data = image.read()
                        require(digest(data) == Path(entry.name).stem, "Image SHA-256 mismatch")
                        target = destination / Path(entry.name).name
                        pending.append(writers.submit(target.write_bytes, data))
                        remaining.remove(entry.name)
                        if len(pending) >= 12:
                            pending.pop(0).result()
        for job in pending:
            job.result()
    require(not remaining, f"Missing {len(remaining)} source images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Pinned upstream snapshot")
    parser.add_argument("--index", required=True, type=Path, help="Pinned reasoning.jsonl")
    parser.add_argument("--out", required=True, type=Path, help="New staging directory")
    parser.add_argument("--sample", action="store_true", help="Emit the five review examples")
    args = parser.parse_args()
    raw = args.index.read_bytes()
    require(digest(raw) == INDEX_SHA256, "Index checksum mismatch")
    groups = [json.loads(line) for line in raw.splitlines()]
    records, images, unique = [], set(), set()
    for i in REVIEW if args.sample else range(len(groups)):
        group = groups[i]
        record, pictures = convert(read_last(args.source, group), group)
        require(record["uid"] not in unique, "Repeated trajectory")
        unique.add(record["uid"])
        records.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        images.update(pictures)
    args.out.mkdir(parents=True, exist_ok=False)
    copy_images(args.source, args.out / "frames", images)
    for name in ("contract.json", "submission.json"):
        shutil.copyfile(Path(__file__).resolve().with_name(name), args.out / name)
    (args.out / "rollouts.jsonl").write_text("\n".join(records) + "\n", encoding="utf-8")
    print(f"{len(records)} eval trajectories, {len(images)} distinct images")


if __name__ == "__main__":
    main()
