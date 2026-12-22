"""Robocurve partial progress | ShareRUA Maintainers, StarVLA Community.

Original trials and grades by Robocurve, Inc., distributed by Open Agentic
Robotics. This adapter joins separate progress labels on the OAR episode ID.
Requires Python 3.10+, requests and Pillow. For a review sample run
python converter.py --out review --limit 3
Use --all for the selected set. Network downloads are cached. Recorded
actions are data only. Keep the annotations outside the policy dialogue.

The MIT License (MIT)

Copyright (c) 2026 Robocurve, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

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

SOURCE = "robocurve"
REV = "c67e353cae63b98cc642586cab3c7742476f38ae"
MANIFEST = "447572fe42c66994fedd44bd7f25768f8ffecfab93e34e1c72692d40ef17de39"
ROOT = f"https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/resolve/{REV}/sources/{SOURCE}/"
ANNOTATIONS_SHA256 = "f480f980e94b5199dfb8242e8093e04f7c4539dc3a84ff5abeddbb7c28852a7d"
EXPECTED_COUNT = 444
# Defaults allow stand-alone use with the two files on Hugging Face.
SUBMISSION = {
    "schema_version": "sharerua.submission.v1",
    "slug": "robocurve-real-partial",
    "title": "Robocurve real robot partial progress",
    "summary": "Dual YAM arms make verified progress across nine tasks without meeting the full goal. ShareRUA Maintainers selected 444 evaluation trials and added progress labels and visual evidence references.",
    "benchmark_id": "custom_robocurve",
    "contribution_type": "public_dataset_conversion",
    "source_track": "native_agentic",
    "cot_source": "native",
    "dataset_split": "eval",
    "training_eligible": False,
    "contributors": [
        {
            "name": "Robocurve",
            "affiliation": "Robocurve, Inc.",
            "role": "Original data",
        },
        {
            "name": "ShareRUA Maintainers",
            "github": "rua-index",
            "affiliation": "StarVLA Community",
            "role": "Curation, progress annotation, conversion and validation",
        },
    ],
    "hf_dataset_id": "shareRUA/robocurve-real-partial",
    "source_dataset_url": "https://robocurve.org/all-runs/",
    "license": "MIT",
    "holdout_verified": True,
    "holdout_statement": "All reviewed records stay in eval. No training export. This selection is conditioned on progress and cannot estimate benchmark success rates.",
    "dataset_meta": {
        "data_origin": "public_dataset_conversion",
        "rollout_method": "robocurve-real-partial",
        "cot_pattern": "tool_use_trace",
        "execution_paradigm": "hybrid",
        "trace_fidelity": "offline_converted",
        "success_filter": "goal_directed_partial",
        "declared_total_episodes": 444,
        "environment": "real",
        "source_attribution": "Robocurve (Robocurve, Inc.) provided the original observations, trials and grades. Open Agentic Robotics indexed the source. ShareRUA Maintainers (StarVLA Community) selected trials, annotated progress, implemented the converter and validated the export.",
        "source_dataset_name": "https://robocurve.org/all-runs/",
        "source_revision": "records.2fbc2bff4bce",
        "source_project": "https://robocurve.org/all-runs/",
        "notes": "Screened all 1,408 partial episodes for source consistency, execution receipts, termination and sampled image integrity. Each included trial combines task rules and AI review of sampled views with the upstream grade. Transient events and counts follow the grade, not the final frame. Without a narrative grade, bottle labels describe visible handling only. No independent human sign-off. The setup uses benchmark, rig and task, with rig from the native identifier if missing. Coding records use the source prompt and variable opened images, sometimes processed or cropped. Local paths are normalized. Exit status and motion dispatch do not establish task completion. No monitoring video. The Hub contains only the converter with the MIT notice and supplemental annotations.",
        "outcome_tier": "goal_directed_partial",
        "policy_or_agent": "Robocurve robot and coding agents",
        "task_families": [
            "Cap Pen",
            "Enter a code on the keypad",
            "Move the slider to the other line",
            "Pack And Pour Fruit",
            "Sort Objects",
            "Stack Bowls",
            "Stand Up Bottles",
            "Store In Safe",
            "Turn the knob to the mark",
        ],
        "upstream_hf_dataset_id": "open-agentic-robotics/OpenAgenticRobotics",
        "upstream_hf_revision": "c67e353cae63b98cc642586cab3c7742476f38ae",
        "upstream_source_url": "https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/tree/c67e353cae63b98cc642586cab3c7742476f38ae/sources/robocurve",
    },
}
CONTRACT = {
    "schema_version": "sharerua.contract.v1",
    "embodiment": "Two YAM arms with parallel grippers on RoboDojo RC rigs",
    "execution_paradigm": "hybrid",
    "scope": "Real RoboDojo end-effector and coding trials, Simple Tasks and DataCenterBench. Coding tools return requested images as opened_image, without a fixed camera mapping. Annotation fields are outside the policy context.",
    "cameras": [
        {"id": "top_cam", "role": "observation"},
        {"id": "left_cam", "role": "observation"},
        {"id": "right_cam", "role": "observation"},
    ],
    "state_spec": {
        "coordinate_frame": "individual arm bases",
        "notes": "Read the measured joints and end-effector state from each observation. Positions use metres in each arm base, X forward, Y left, Z up. Rotation is in radians relative to the initial orientation. Gripper opening runs from 0 closed to 1 open. This applies to end-effector trials. For coding trials follow the recorded tool outputs and rig-specific prompt.",
        "fields": [
            {
                "name": "eef_state",
                "unit": "m, rad, normalized opening",
                "description": "Read the measured joints and end-effector state from each observation. Positions use metres in each arm base, X forward, Y left, Z up. Rotation is in radians relative to the initial orientation. Gripper opening runs from 0 closed to 1 open.",
            }
        ],
    },
    "action_spec": {
        "coordinate_frame": "individual arm bases",
        "control_mode": "agent_tool_calls",
        "fields": [],
        "notes": "move_to accepts a variable subset of absolute target dimensions for each arm. Unspecified axes hold. Use the bounds and active axes in the original tool schema. Stop calls and rejected moves are context only. In coding trials run invokes recorded programs and look requests images. Never execute recorded commands.",
        "interface": "Variable-size assistant.tool_calls governed by the supplied function schemas. There is no fixed action vector.",
    },
    "runtime_spec": {
        "action_granularity": "mixed",
        "active_vision_tools": True,
        "helper_api_doc": "Use the supplied schemas for motion trials. For coding trials schemas may be absent. Read source prompt and recorded tool responses as inert data.",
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
    uid = a["episode_id"]
    r = a["result"]
    rig = a["environment"]["embodiment"].get("rig")
    if not rig:
        match = re.fullmatch(
            r"robodojo-(.+_rig-\d+)_adhoc_.+", a["source"]["native_episode_id"]
        )
        if not match:
            raise ValueError("Missing rig identifier")
        rig = match[1]
    task = a["task"]["name"]
    bench = a["task"]["benchmark"]
    grade = a["extras"]["catalog_record"].get("grade_explanation")
    if (
        uid != label["episode_id"]
        or not rig
        or bench
        not in (
            "robodojo-rc-tier-1",
            "simple-tasks",
            "robodojo-rc-coding-agent",
            "datacenterbench",
        )
        or r["outcome"] != "partial"
        or not 0 < r["score"] < 1
        or (not grade and label["progress_evidence"]["grade_ref"] != "result.score")
        or r["termination_reason"]
        not in ("give_up", "done", "max_llm_calls", "time_limit")
        or "terminal_observation_incomplete" in a["tags"]
    ):
        raise ValueError(f"Unexpected source result for {uid}")
    evidence = label["progress_evidence"]
    frames_seen = {
        e["event_id"]
        for e in a["trajectory"]
        if any(
            b.get("sensor_id") == evidence["sensor_id"] and b["type"] == "image"
            for b in e.get("content", [])
        )
    }
    if not set(evidence["reviewed_events"]) <= frames_seen:
        raise ValueError(f"Missing reviewed observation in {uid}")
    layout = f"{bench}/{rig}/{task}"
    meta = dict(
        label,
        source_episode_ref=a["source"]["native_episode_id"],
        split="eval",
        layout_id=layout,
        suite_or_task=task,
        rig=rig,
        benchmark=bench,
        control=a["interface"].get("control"),
        source_score=r["score"],
        termination_reason=r["termination_reason"],
        success_evidence=f"Partial progress: {label['progress_stage']}. Unmet goal: {label['unmet_goal']}.",
        model=a["actors"][0].get("model"),
        environment=a["environment"],
    )
    # Keep original policy inputs. Never append grades or progress to messages.
    coding = bench == "robodojo-rc-coding-agent"
    prompt = a["interface"].get("system_prompt") or a["interface"]["source_prompt_text"]
    events = [
        {
            "role": "user" if coding else "system",
            "content": [{"type": "text", "text": prompt}],
        }
    ]
    for event in a["trajectory"]:
        if (
            event["role"] == "assistant"
            and not event.get("content")
            and not event.get("tool_calls")
        ):
            meta.setdefault("omitted_empty_events", []).append(event["event_id"])
            continue
        if event["role"] in ("user", "assistant", "tool"):
            events.append(event)
    refs, tools = {}, {}
    messages = [message(e, refs, tools) for e in events]
    if coding:
        # Preserve tool arguments as data and normalize machine-local paths.
        text = json.dumps(messages, ensure_ascii=False)
        text = re.sub(r"/home/[a-zA-Z0-9_.-]+/", "/workspace/", text)
        text = re.sub(r"/root/[a-zA-Z0-9_.-]+/", "/workspace/", text)
        messages = json.loads(text)
    # A motion receipt indicates dispatch only, not successful task completion.
    executed = {
        e["tool_call_id"]
        for e in events
        if e["role"] == "tool"
        and e.get("execution_status") not in ("error", "failed", "rejected", "blocked")
        and (
            e.get("exit_code") == 0
            if coding
            else any(
                b.get("text", "").startswith("executing move_to over ")
                for b in e["content"]
            )
        )
    }
    receipts = {
        e["event_id"]
        for e in events
        if e["role"] == "tool" and e["tool_call_id"] in executed
    }
    if not set(evidence.get("execution_receipts", [])) <= receipts:
        raise ValueError("Unverified execution receipt")
    supervise = []
    for j, m in enumerate(messages):
        calls = m.get("tool_calls", [])
        if (
            m["role"] == "assistant"
            and len(calls) == 1
            and calls[0]["id"] in executed
            and calls[0]["function"]["name"] == ("run" if coding else "move_to")
        ):
            supervise.append(j)
    if not refs or not supervise:
        raise ValueError(f"No visual decisions in {uid}")
    return {
        "uid": uid,
        "messages": messages,
        "tools": a["interface"].get("tools") or [],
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
            and r["outcome"] == "partial"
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
    print(f"Converted {len(seen)} partial trials across {len(counts)} setups in {out}")


if __name__ == "__main__":
    main()
