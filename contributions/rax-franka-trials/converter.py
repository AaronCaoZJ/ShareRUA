"""RAX Franka and RB-Y1 physical execution trials | ShareRUA Maintainers, StarVLA Community.

Original dataset by Runhan Huang and the RAX team. Selected physical execution attempts. No raw session data included.

Source terms: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
See the source links, credits and changes in SUBMISSION. The labels are
supplementary and separate from the recorded policy context.
Python 3.10+, pip install requests Pillow. Run converter.py --out review
--limit 3 or use --all. Treat all logged programs as inert data.
"""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SOURCE = "rax"
REV = "c67e353cae63b98cc642586cab3c7742476f38ae"
MANIFEST = "101ee5a766705c9d029915f61437f7bc2fac16d7730c2064752835ee6371d8c1"
ROOT = f"https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/resolve/{REV}/sources/{SOURCE}/"
ANNOTATIONS_SHA256 = "ec6b9df8bf0f565528d01b07960491d0940f3dfd129efac7b6d1ecc8f97ebb17"
EXPECTED_COUNT = 8
SUBMISSION = {
    "schema_version": "sharerua.submission.v1",
    "slug": "rax-franka-trials",
    "title": "RAX Franka and RB-Y1 physical execution trials",
    "summary": "Eight physical execution windows across Franka FR3 and RB-Y1 sessions. ShareRUA Maintainers identified the attempts and annotated physical completion using visual observations, tool feedback and session assessments. Some attempts include operator guidance or retries.",
    "benchmark_id": "custom_rax",
    "contribution_type": "public_dataset_conversion",
    "source_track": "native_agentic",
    "cot_source": "none",
    "dataset_split": "eval",
    "training_eligible": False,
    "contributors": [
        {
            "name": "Runhan Huang and the RAX team",
            "affiliation": "Harvard University, NVIDIA, UC Berkeley, MIT and Stanford University",
            "role": "Original data",
        },
        {
            "name": "ShareRUA Maintainers",
            "github": "rua-index",
            "affiliation": "StarVLA Community",
            "role": "Curation, progress annotation, conversion and validation",
        },
    ],
    "hf_dataset_id": "shareRUA/rax-franka-trials",
    "source_dataset_url": "https://huggingface.co/datasets/robot-agent-exploration/robot-session-logs/tree/0dfbce2c07293a725c05fc7db2d2a7873f11606a",
    "license": "CC-BY-4.0",
    "holdout_verified": True,
    "holdout_statement": "All selected trials and windows remain in eval. No training export. This curated subset cannot estimate benchmark success rates.",
    "dataset_meta": {
        "data_origin": "public_dataset_conversion",
        "rollout_method": "rax-franka-trials",
        "cot_pattern": "tool_use_trace",
        "execution_paradigm": "cli_coding_agent",
        "trace_fidelity": "projected_execution",
        "success_filter": "success_only",
        "declared_total_episodes": 8,
        "environment": "real",
        "source_attribution": "Runhan Huang and the RAX team (Harvard University, NVIDIA, UC Berkeley, MIT and Stanford University) released the sessions. Open Agentic Robotics indexed the records. ShareRUA Maintainers (StarVLA Community) sliced trials, labeled progress and results, projected the robot interactions and verified the conversion.",
        "source_dataset_name": "robot-agent-exploration/robot-session-logs",
        "source_revision": "0dfbce2c07293a725c05fc7db2d2a7873f11606a",
        "source_project": "https://robot-agent-exploration.com/",
        "notes": "The source sessions stay unknown. Trial success refers to physical completion within the identified execution attempt, allowing operator setup. Derived from recorded images, tool feedback and source context. AI-reviewed, without independent human sign-off. The projection omits software development, free-form reasoning and host prompts. Keep logged actions inert. No full-session success rate or autonomous evaluation is implied. The Hub contains only the converter and supplemental annotations. Retains the original repository slug. Controller windows include selected shell calls and image reads. Some show retries or operator guidance. Sensor-free image references denote file views. Only the chosen execution windows carry completion labels.",
        "outcome_tier": "success_complete",
        "policy_or_agent": "RAX coding agents on Franka FR3 and RB-Y1",
        "task_families": [
            "Cube retrieval",
            "Air fryer loading",
            "Wipe table",
            "Peg insertion L1",
            "Box transfer",
            "Chair tuck",
            "Multi-object room reset",
            "Bandu tower",
        ],
        "upstream_hf_dataset_id": "open-agentic-robotics/OpenAgenticRobotics",
        "upstream_hf_revision": "c67e353cae63b98cc642586cab3c7742476f38ae",
        "upstream_source_url": "https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/tree/c67e353cae63b98cc642586cab3c7742476f38ae/sources/rax",
    },
}
CONTRACT = {
    "schema_version": "sharerua.contract.v1",
    "embodiment": "Franka FR3 with parallel gripper or RB-Y1 mobile bimanual robot",
    "execution_paradigm": "cli_coding_agent",
    "scope": "One bounded physical attempt per selected session. Inspect the embodiment and task in each record. Includes both direct robot tools and selected controller interactions. The Bandu trial uses file views of paired cameras.",
    "cameras": [
        {"id": "left", "role": "external"},
        {"id": "right", "role": "external"},
        {"id": "wrist", "role": "eye_in_hand"},
        {"id": "head_camera", "role": "observation"},
        {"id": "file_view", "role": "observation"},
    ],
    "state_spec": {
        "coordinate_frame": "robot_base",
        "notes": "Franka only. Franka base frame. TCP positions in metres, quaternion xyzw in native calls, joint angles in radians. Use per-frame calibration. Wrist depth has limits at short range. For RB-Y1 use the named components, odometry and head camera in individual receipts. File views have no implied calibration.",
        "fields": [
            {
                "name": "tcp_position",
                "unit": "m",
                "shape": [3],
                "description": "Measured TCP position",
            },
            {
                "name": "tcp_quaternion",
                "unit": "xyzw",
                "shape": [4],
                "description": "Measured tool orientation",
            },
        ],
    },
    "action_spec": {
        "coordinate_frame": "robot_base",
        "control_mode": "agent_tool_calls",
        "fields": [],
        "notes": "Follow native absolute or relative pose calls, joint presets, gripper and observation requests, and recorded controller programs. Preserve widths in metres and forces in newtons. Do not execute these programs. RB-Y1 uses platform-specific base, torso, joint and gripper commands. Retain the explicit units in the controller calls and responses.",
        "interface": "Variable tool arguments including pose, gripper and observation commands.",
    },
    "runtime_spec": {
        "action_granularity": "mixed",
        "active_vision_tools": True,
        "helper_api_doc": "franka_observe returns selected cameras and state. Movement commands return state or errors. Controller calls are logged as data only. RB-Y1 head observations and controller file reads are selective. Read results can be processed views. Local paths are normalized.",
    },
}
CAP = 20
session = requests.Session()
session.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
        )
    ),
)


def checked(cache, name, digest, root=ROOT):
    path = cache / name
    tmp = path.with_suffix(path.suffix + ".part")
    if not path.is_file():
        with session.get(root + name, stream=True, timeout=150) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.replace(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    if h.hexdigest() != digest:
        raise ValueError(f"Checksum mismatch. Remove {path} and retry.")
    return path


def frames(cache, out, media, refs):
    # Coalesce nearby offsets. Byte ranges refer to content, excluding tar headers.
    pending = []
    for key, b in sorted(refs.items(), key=lambda p: p[1]["offset"]):
        if b["uri"].split("#")[0] != media:
            raise ValueError("Unexpected media shard")
        if not (cache / key).exists():
            pending.append(b)
    while pending:
        start = pending[0]["offset"]
        end = start
        group = []
        while pending and pending[0]["offset"] <= min(start + 8_000_000, end + 512_000):
            b = pending.pop(0)
            end = max(end, b["offset"] + b["length"])
            group.append(b)
        with session.get(
            ROOT + media,
            headers={"Range": f"bytes={start}-{end - 1}"},
            stream=True,
            timeout=150,
        ) as r:
            if r.status_code != 206 or not r.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {start}-{end - 1}/"):
                raise OSError(
                    f"Expected partial response for {media}, got {r.status_code}"
                )
            data = r.content
        for b in group:
            i = b["offset"] - start
            raw = data[i : i + b["length"]]
            if hashlib.sha256(raw).hexdigest() != b["sha256"]:
                raise ValueError("Bad media checksum")
            (cache / b["sha256"]).write_bytes(raw)
    for key, b in refs.items():
        raw = (cache / key).read_bytes()
        if hashlib.sha256(raw).hexdigest() != key:
            raise ValueError("Corrupt cached image " + key)
        (out / image_path(b)).write_bytes(raw)


def image_path(block):
    key = block["sha256"]
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid image ID")
    suffix = Path(block["uri"]).suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
        raise ValueError("Unexpected image extension")
    return "frames/" + key + suffix


def message(e, refs, tools):
    role = e["role"]
    body = []
    reasoning = []
    for b in e.get("content") or []:
        if b["type"] == "image":
            body.append({"type": "image", "image": image_path(b)})
            refs[b["sha256"]] = b
        elif b["type"] == "text":
            body.append({"type": "text", "text": b["text"]})
        elif b["type"] == "rationale" and role == "assistant":
            reasoning.append(b["text"])
        else:
            raise ValueError(f"Unrecognized block {b['type']}")
    m = {"role": role, "content": body}
    if role == "assistant":
        m["content"] = "".join(b["text"] for b in body)
        if reasoning:
            m["reasoning_content"] = "\n".join(reasoning)
        for call in e.get("tool_calls") or []:
            if call.get("derived_from"):
                continue
            fn = call["function"]
            tools[call["id"]] = fn["name"]
            m.setdefault("tool_calls", []).append(
                {"id": call["id"], "type": "function", "function": fn}
            )
    if role == "tool":
        m["tool_call_id"] = e["tool_call_id"]
        m["name"] = tools[e["tool_call_id"]]
    return m


def labels(cache, source, sub):
    if source is None:
        local = Path(__file__).with_name("annotations.jsonl")
        if local.is_file():
            source = local
        else:
            revision = sub.get("hf_revision", "main")
            root = f"https://huggingface.co/datasets/{SUBMISSION['hf_dataset_id']}/resolve/{revision}/"
            label_dir = cache / ANNOTATIONS_SHA256
            label_dir.mkdir(exist_ok=True)
            source = checked(label_dir, "annotations.jsonl", ANNOTATIONS_SHA256, root)
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ANNOTATIONS_SHA256:
        raise ValueError("Use annotations.jsonl from the matching converter revision")
    records = {}
    for item in map(json.loads, raw.splitlines()):
        uid = item["episode_id"]
        if (
            uid in records
            or item["success"] is not True
            or item["outcome_tier"] != "success_complete"
        ):
            raise ValueError(f"Bad annotation for {uid}")
        records[uid] = item
    if len(records) != EXPECTED_COUNT:
        raise ValueError("Unexpected annotation count")
    return records


def convert(a, label):
    if (
        a["environment"]["domain"] != "real"
        or a["environment"]["embodiment"]["name"] not in ("franka", "rby1")
        or a["result"]["outcome"] != "unknown"
    ):
        raise ValueError("Expected the original real session")
    spec = label["trial"]
    source = a["trajectory"]
    pos = {e["event_id"]: i for i, e in enumerate(source)}
    events = source[pos[spec["start"]] : pos[spec["end"]] + 1]
    by_id = {e["event_id"]: e for e in events}
    for event_id in label["progress_evidence"]["reviewed_events"]:
        if not any(b["type"] == "image" for b in by_id[event_id]["content"]):
            raise ValueError("Missing reviewed observation")
    for event_id in label["progress_evidence"]["tool_receipts"]:
        e = by_id[event_id]
        if e["role"] != "tool" or e.get("execution_status") == "error":
            raise ValueError("Missing milestone receipt")
    # Project only native robot calls and the controller invocations for
    # physical execution. Never run the logged programs.
    results = {e["tool_call_id"]: e for e in events if e["role"] == "tool"}
    calls = {}
    for event in events:
        for c in event.get("tool_calls", []):
            fn = c["function"]["name"]
            if fn.startswith("mcp__robot__") or (
                fn in ("Bash", "Read")
                and event["event_id"] in spec["controller_events"]
            ):
                calls[c["id"]] = c
    if not set(calls) <= results.keys():
        raise ValueError("Missing tool response")
    refs = {}
    tools = {}
    supervise = []
    timeline = []
    # This task prompt is reconstructed from the source task definition.
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": a["task"]["instruction"]}],
        }
    ]
    for e in events:
        if e["role"] == "assistant":
            kept = [c for c in e.get("tool_calls", []) if c["id"] in calls]
            if not kept:
                continue
            e = dict(e, content=[], tool_calls=kept)
            if all(
                c["function"]["name"] != "Read"
                and not any(
                    marker in str(results[c["id"]]["content"]).lower()
                    for marker in (
                        "no_action_executed",
                        "exit code 1",
                        "traceback (most recent call last)",
                        "command running in background",
                        'control_uncertain": true',
                    )
                )
                and results[c["id"]].get("execution_status")
                not in ("error", "failed", "rejected", "blocked")
                and c["function"]["name"] != "mcp__robot__request_operator"
                for c in kept
            ):
                supervise.append(len(messages))
        elif e["role"] == "tool":
            if e["tool_call_id"] not in calls:
                continue
        elif e["role"] != "user" or e["event_id"] not in spec["operator_events"]:
            continue
        m = message(e, refs, tools)
        # Normalize run-specific machine paths. Retain the API's frame IDs.
        text = json.dumps(m, ensure_ascii=False)
        text = re.sub(
            r"/opt/rax/runtime/sessions/[^/\s]+/agent-workspace", "/workspace", text
        )
        text = re.sub(r"/home/[^/\s]+/", "/workspace/", text)
        text = re.sub(r"/(?:private/)?tmp/[^/\s]+/", "/scratch/", text)
        messages.append(json.loads(text))
        timeline.append([len(messages) - 1, e["event_id"], e.get("t_ms")])
    if not set(
        label["progress_evidence"]["reviewed_events"]
        + label["progress_evidence"]["tool_receipts"]
    ) <= {row[1] for row in timeline}:
        raise ValueError("Evidence omitted by projection")
    if not refs or len(supervise) < 2:
        raise ValueError("Missing visual interaction")
    task = a["task"]["name"]
    uid = f"{a['episode_id']}-{spec['start']}-{spec['end']}"
    meta = dict(
        label,
        episode_id=uid,
        source_session_id=a["episode_id"],
        source_episode_ref=a["source"]["native_episode_id"],
        source_session_outcome=a["result"]["outcome"],
        split="eval",
        suite_or_task=task,
        layout_id=f"{a['environment']['embodiment']['name']}/{task}",
        source_timeline=timeline,
        context_fidelity="reconstructed",
        success_evidence=label["progress_evidence"]["basis"],
        model=a["actors"][0].get("model"),
        environment=a["environment"],
    )
    return {
        "uid": uid,
        "messages": messages,
        "supervise": supervise,
        "meta": meta,
    }, refs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("The MIT License")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path(".oar-cache"))
    ap.add_argument(
        "--annotations",
        type=Path,
        help="Optional local copy of the pinned supplemental labels",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Select the first N annotations. The first three form the review sample.",
    )
    mode.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.limit <= EXPECTED_COUNT:
        ap.error(f"Choose 1 to {EXPECTED_COUNT} or --all")
    cache = args.cache / SOURCE
    cache.mkdir(parents=True, exist_ok=True)
    out = args.out
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for name, default in [("submission.json", SUBMISSION), ("contract.json", CONTRACT)]:
        f = Path(__file__).with_name(name)
        payload = (
            f.read_bytes()
            if f.exists()
            else (json.dumps(default, ensure_ascii=False, indent=2) + "\n").encode()
        )
        if f.resolve() != (out / name).resolve():
            (out / name).write_bytes(payload)
    sub = json.loads((out / "submission.json").read_bytes())
    items = labels(cache, args.annotations, sub)
    chosen = set(items if args.all else list(items)[: args.limit])
    manifest = json.loads(checked(cache, "manifest.json", MANIFEST).read_bytes())
    with gzip.open(checked(cache, "catalog.jsonl.gz", manifest["catalog_sha256"])) as f:
        candidates = {
            r["episode_id"]: r
            for r in map(json.loads, f)
            if r["episode_id"] in chosen
            and r["outcome"] == "unknown"
            and r["recording_scope"] == "session"
        }
    if set(candidates) != chosen:
        raise ValueError("Catalog mismatch")
    wanted = {r["episode_file"] for r in candidates.values()}
    counts = Counter()
    seen = set()
    temp = out / "rollouts.jsonl.partial"
    with temp.open("w", encoding="utf8") as dest:
        for pair in manifest["pairs"]:
            if pair["episodes"] not in wanted:
                continue
            path = checked(cache, pair["episodes"], pair["episodes_sha256"])
            with gzip.open(path) as f:
                for a in map(json.loads, f):
                    uid = a["episode_id"]
                    if uid not in chosen:
                        continue
                    row, refs = convert(a, items[uid])
                    layout = row["meta"]["layout_id"]
                    if uid in seen or counts[layout] >= CAP:
                        raise ValueError(f"Duplicate or over cap: {uid}")
                    frames(cache, out, pair["media"], refs)
                    dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                    seen.add(uid)
                    counts[layout] += 1
    if seen != chosen:
        raise ValueError("Incomplete conversion")
    temp.replace(out / "rollouts.jsonl")
    print(f"Converted {len(seen)} trials across {len(counts)} setups in {out}")


if __name__ == "__main__":
    main()
