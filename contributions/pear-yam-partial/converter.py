"""PEAR bimanual YAM partial progress | ShareRUA Maintainers, StarVLA Community.

Original dataset by the PEAR team, MIT HAN Lab. Adds goal-directed progress labels and masks failed or rejected commands.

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

SOURCE = "pear-real"
REV = "c67e353cae63b98cc642586cab3c7742476f38ae"
MANIFEST = "d0230e25c97aad50afd8f3574ae2bd3374fe70ec7a573950a71912adc8a41c8c"
ROOT = f"https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/resolve/{REV}/sources/{SOURCE}/"
ANNOTATIONS_SHA256 = "f5d829c11f6686dcb29fd5855353a401b5054dedc562b6733ad2a0e62e6fa6a1"
EXPECTED_COUNT = 71
SUBMISSION = {
    "schema_version": "sharerua.submission.v1",
    "slug": "pear-yam-partial",
    "title": "PEAR bimanual YAM partial progress",
    "summary": "71 operator-labeled failures with visual evidence of block alignment work or a directed pickup attempt. The original failure labels remain intact. ShareRUA Maintainers curated the subset and added progress labels for evaluation.",
    "benchmark_id": "real_bimanual",
    "contribution_type": "public_dataset_conversion",
    "source_track": "native_agentic",
    "cot_source": "native",
    "dataset_split": "eval",
    "training_eligible": False,
    "contributors": [
        {"name": "PEAR team", "affiliation": "MIT HAN Lab", "role": "Original data"},
        {
            "name": "ShareRUA Maintainers",
            "github": "rua-index",
            "affiliation": "StarVLA Community",
            "role": "Curation, progress annotation, conversion and validation",
        },
    ],
    "hf_dataset_id": "shareRUA/pear-yam-partial",
    "source_dataset_url": "https://huggingface.co/datasets/zhuoyang20/pear-real-robot-evals-oar/tree/38ca7dbcca6d5eee63cbfc51b6e9c3acf80db9cf",
    "license": "CC-BY-4.0",
    "holdout_verified": True,
    "holdout_statement": "All selected trials and windows remain in eval. No training export. This curated subset cannot estimate benchmark success rates.",
    "dataset_meta": {
        "data_origin": "public_dataset_conversion",
        "rollout_method": "pear-yam-partial",
        "cot_pattern": "stepwise_visual_cot",
        "execution_paradigm": "direct_action",
        "trace_fidelity": "offline_converted",
        "success_filter": "goal_directed_partial",
        "declared_total_episodes": 71,
        "environment": "real",
        "source_attribution": "PEAR team (MIT HAN Lab) collected and labeled the trials. Open Agentic Robotics indexed the recordings. ShareRUA Maintainers (StarVLA Community) selected trials, added progress labels, converted and validated the subset.",
        "source_dataset_name": "zhuoyang20/pear-real-robot-evals-oar",
        "source_revision": "38ca7dbcca6d5eee63cbfc51b6e9c3acf80db9cf",
        "source_project": "https://github.com/mit-han-lab/pear",
        "notes": "All 95 operator failures were checked at the trial and execution levels. Six with station faults were excluded. Progress labels use reviewed head or wrist images, including around gripper closures. Changing the ruler pose does not imply improved alignment. Approach indicates visual grounding and reaching, with no inference of grasp success. Qualitative AI review, no independent human verification of progress. Group by original evaluation and layout or object. Preserve the action text once and mask unexecuted commands. The Hub hosts only supplemental labels and the converter.",
        "outcome_tier": "goal_directed_partial",
        "policy_or_agent": "Qwen3.8-27B, PEAR and PEAR-LIBERO_only",
        "task_families": ["Block alignment", "Object pickup"],
        "upstream_hf_dataset_id": "open-agentic-robotics/OpenAgenticRobotics",
        "upstream_hf_revision": "c67e353cae63b98cc642586cab3c7742476f38ae",
        "upstream_source_url": "https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/tree/c67e353cae63b98cc642586cab3c7742476f38ae/sources/pear-real",
    },
}
CONTRACT = {
    "schema_version": "sharerua.contract.v1",
    "embodiment": "Bimanual YAM with parallel grippers",
    "execution_paradigm": "direct_action",
    "scope": "Bimanual block alignment and pickup attempts. Preserve native observations, rationales and text actions once. Operator judgments and execution metadata are outside the policy dialogue.",
    "cameras": [
        {"id": "head", "role": "observation"},
        {"id": "left_wrist", "role": "eye_in_hand"},
        {"id": "right_wrist", "role": "eye_in_hand"},
    ],
    "state_spec": {
        "coordinate_frame": "shared base midpoint",
        "notes": "Position in cm, fixed-axis XYZ Euler angles in rad, finger opening in cm. X forward, Y left, Z up.",
        "fields": [
            {
                "name": "left_arm.xyz",
                "shape": [3],
                "unit": "cm",
                "description": "Measured EEF position",
            },
            {
                "name": "left_arm.roll_pitch_yaw",
                "shape": [3],
                "unit": "rad",
                "description": "Fixed-axis XYZ angles",
            },
            {
                "name": "left_gripper.width",
                "shape": [1],
                "unit": "cm",
                "description": "Measured jaw opening",
            },
            {
                "name": "right_arm.xyz",
                "shape": [3],
                "unit": "cm",
                "description": "Measured EEF position",
            },
            {
                "name": "right_arm.roll_pitch_yaw",
                "shape": [3],
                "unit": "rad",
                "description": "Fixed-axis XYZ angles",
            },
            {
                "name": "right_gripper.width",
                "shape": [1],
                "unit": "cm",
                "description": "Measured jaw opening",
            },
        ],
    },
    "action_spec": {
        "coordinate_frame": "shared base midpoint",
        "control_mode": "bimanual_delta",
        "fields": [
            {
                "name": "left_arm.xyz",
                "shape": [3],
                "unit": "cm",
                "description": "Delta from measured EEF position",
            },
            {
                "name": "left_arm.roll_pitch_yaw",
                "shape": [3],
                "unit": "rad",
                "description": "Additive Euler changes",
            },
            {
                "name": "left_gripper.width",
                "shape": [1],
                "unit": "sign",
                "description": "Positive opens, negative closes, zero holds",
            },
            {
                "name": "right_arm.xyz",
                "shape": [3],
                "unit": "cm",
                "description": "Delta from measured EEF position",
            },
            {
                "name": "right_arm.roll_pitch_yaw",
                "shape": [3],
                "unit": "rad",
                "description": "Additive Euler changes",
            },
            {
                "name": "right_gripper.width",
                "shape": [1],
                "unit": "sign",
                "description": "Positive opens, negative closes, zero holds",
            },
        ],
        "notes": "Add the commanded deltas to the observed pose. Positive width opens fully, negative closes, zero holds. Each camera is 640 x 480.",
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
            or item["success"] is not False
            or item["outcome_tier"] != "goal_directed_partial"
        ):
            raise ValueError(f"Bad annotation for {uid}")
        records[uid] = item
    if len(records) != EXPECTED_COUNT:
        raise ValueError("Unexpected annotation count")
    return records


def convert(a, label):
    r = a["result"]
    ex = a["extras"]
    ev = ex["evaluation"]
    if r["outcome"] != "failure" or r["termination_reason"] not in (
        "stopped_by_operator",
        "model_output_reached_length_limit",
    ):
        raise ValueError("Unexpected PEAR outcome")
    accepted = set()
    for t in ex["per_turn"]:
        result = t.get("execution") or {}
        if "station fault" in str(result.get("error")).lower():
            raise ValueError("Hardware fault")
        if result.get("status") == "completed" and not result.get("error"):
            accepted.add(t["response_event_id"])
    evidence = label["progress_evidence"]
    obs = {
        e["event_id"]: {
            b.get("sensor_id") for b in e["content"] if b["type"] == "image"
        }
        for e in a["trajectory"]
        if e["role"] == "user"
    }
    if not all(set(evidence["sensors"]) <= obs[k] for k in evidence["reviewed_events"]):
        raise ValueError("Missing reviewed image")
    refs = {}
    messages = []
    supervise = []
    prompt = a["interface"].get("system_prompt")
    if prompt:
        messages.append(
            {"role": "system", "content": [{"type": "text", "text": prompt}]}
        )
    for event in a["trajectory"]:
        if event["role"] not in ("assistant", "user"):
            continue
        if event["role"] == "assistant" and event["event_id"] in accepted:
            supervise.append(len(messages))
        messages.append(message(event, refs, {}))
    if len(supervise) < 2:
        raise ValueError("Too few executed actions")
    meta = dict(
        label,
        source_episode_ref=a["source"]["native_episode_id"],
        split="eval",
        suite_or_task=a["task"]["name"],
        layout_id=f"{ev['name']}/{ev.get('layout') or ev['object']}",
        evaluation=ev,
        source_outcome=r["outcome"],
        success_evidence=f"Operator failure. Progress: {label['progress_stage']}. Unmet goal: {label['unmet_goal']}.",
        termination_reason=r["termination_reason"],
        model=a["actors"][0].get("model"),
        environment=a["environment"],
    )
    return {
        "uid": a["episode_id"],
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
            and r["outcome"] == "failure"
            and r["recording_scope"] == "complete_episode"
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
