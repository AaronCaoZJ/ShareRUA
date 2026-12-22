"""PEAR bimanual YAM partial progress | Local ShareRUA conversion | CC-BY-4.0
PEAR team (MIT HAN Lab) collected and labeled the trials. ShareRUA Maintainers (StarVLA Community) selected trials, added progress labels, converted and validated the subset.
The PEAR team published this real-robot evaluation export for a specific third-party project. Resolve the author’s dataset by its stable Hub ID and verify the pinned files before use.
Python 3.10+. Install with pip install requests Pillow.
Run converter.py --out review for three samples, --all --out data for the capped set.
Use --source-dir PATH to reuse a local author snapshot. --offline prohibits network access.
Keep original terms and attribution. Never execute recorded commands or actions."""

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

session = requests.Session()
session.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
        )
    ),
)


def digest(b):
    return hashlib.sha256(b).hexdigest()


from functools import lru_cache


@lru_cache(maxsize=1)
def source_root():
    """Resolve the exact author dataset even when the repository is renamed."""
    response = session.get(
        "https://huggingface.co/api/datasets",
        params={"author": "zhuoyang20", "search": "pear"},
        timeout=45,
    )
    response.raise_for_status()
    matches = [
        item["id"]
        for item in response.json()
        if item.get("_id") == SUBMISSION["dataset_meta"]["source_hub_id"]
    ]
    if len(matches) != 1 or not re.fullmatch(r"zhuoyang20/[A-Za-z0-9._-]+", matches[0]):
        raise RuntimeError(
            "Cannot locate the pinned PEAR release. Use --source-dir with the original snapshot."
        )
    return f"https://huggingface.co/datasets/{matches[0]}/resolve/{REV}/"


def checked(cache, name, expected=None, root=None):
    if not name or Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name:
        raise ValueError(name)
    path = cache / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    if not path.is_file():
        if OFFLINE:
            raise FileNotFoundError(path)
        root = root or source_root()
        with session.get(root + quote(name, safe="/"), stream=True, timeout=180) as r:
            r.raise_for_status()
            with tmp.open("wb") as g:
                for b in r.iter_content(1 << 20):
                    g.write(b)
    if expected:
        sha = hashlib.sha256()
        with (path if path.exists() else tmp).open("rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                sha.update(b)
        if sha.hexdigest() != expected:
            raise ValueError("Check source revision or cached file: " + name)
    if not path.exists():
        tmp.replace(path)
    return path


def frame(raw, expected=None):
    key = digest(raw)
    if expected and key != expected:
        raise ValueError("Mismatched source image")
    with Image.open(io.BytesIO(raw)) as im:
        ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[im.format]
        im.verify()
    path = "frames/" + key + ext
    if not (OUT / path).exists() or digest((OUT / path).read_bytes()) != key:
        (OUT / path).write_bytes(raw)
    return path


def main():
    global OFFLINE, OUT, CACHE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cache", type=Path, default=Path(".source-cache"))
    ap.add_argument(
        "--source-dir",
        type=Path,
        help="Local author dataset snapshot, rooted at its repository directory",
    )
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--annotations", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, default=3)
    mode.add_argument("--all", action="store_true")
    mode.add_argument(
        "--count-only",
        action="store_true",
        help="Count eligible source episodes, without validating media",
    )
    args = ap.parse_args()
    if args.limit < 1 or not (args.count_only or args.out):
        ap.error("Provide --out and a positive limit, or --count-only")
    OFFLINE = args.offline
    CACHE = args.source_dir or args.cache / SOURCE / REV
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT = args.out
    here = Path(__file__).parent
    subpath = here / "submission.json"
    sub = json.loads(subpath.read_bytes()) if subpath.is_file() else SUBMISSION
    annotations = labels(CACHE, args.annotations, sub) if ANNOTATED else {}
    selected = {}
    counts = Counter()
    capped = 0
    for native, layout, item in catalog(annotations):
        if native in selected:
            raise ValueError("Duplicate " + native)
        if counts[layout] >= CAP:
            capped += 1
            continue
        selected[native] = (layout, item)
        counts[layout] += 1
    if len(selected) != EXPECTED_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COUNT}, got {len(selected)}. Verify source version and selection."
        )
    print(
        json.dumps(
            dict(
                selected=len(selected),
                over_cap=capped,
                layouts=len(counts),
                max_per_layout=max(counts.values()),
                cap=CAP,
            )
        )
    )
    if args.count_only:
        return
    if not args.all:
        keys = SAMPLE if args.limit <= len(SAMPLE) else list(selected)
        selected = {k: selected[k] for k in keys[: args.limit]}
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    for name in ("submission.json", "contract.json"):
        p = here / name
        if p.is_file():
            if p.resolve() != (OUT / name).resolve():
                shutil.copyfile(p, OUT / name)
        else:
            (OUT / name).write_text(
                json.dumps(
                    sub if name == "submission.json" else CONTRACT,
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n"
            )
    pending = OUT / "rollouts.jsonl.partial"
    seen = set()
    windows = 0
    with pending.open("w", encoding="utf8") as dest:
        for key, rows in convert_selected(selected, annotations):
            if key in seen or not rows:
                raise ValueError("Duplicate or empty trial: " + key)
            seen.add(key)
            for row in rows:
                meta = row["meta"]
                if (
                    meta["layout_id"] != selected[key][0]
                    or meta["source_episode_ref"] != key
                    or not row["supervise"]
                ):
                    raise ValueError("Trial mismatch: " + key)
                meta["source_revision"] = REV
                dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                windows += 1
    if seen != set(selected):
        raise ValueError(f"Missing {len(set(selected) - seen)} source trials")
    pending.replace(OUT / "rollouts.jsonl")
    print(json.dumps(dict(episodes=len(seen), windows=windows)))


SOURCE = "pear-real"
REV = "38ca7dbcca6d5eee63cbfc51b6e9c3acf80db9cf"

SAMPLE = [
    "ef6892af09b745bb97b20ce7c4ccce62",
    "a9edbee89da64732b878d6051ed3ca5d",
    "be10f75632864c99b81628d20e36f898",
]
CAP = 20
EXPECTED_COUNT = 71
ANNOTATED = True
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
    "source_dataset_url": "https://huggingface.co/zhuoyang20#datasets",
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
        "source_attribution": "PEAR team (MIT HAN Lab) collected and labeled the trials. ShareRUA Maintainers (StarVLA Community) selected trials, added progress labels, converted and validated the subset.",
        "source_dataset_name": "PEAR real-robot evaluations (zhuoyang20)",
        "source_revision": "38ca7dbcca6d5eee63cbfc51b6e9c3acf80db9cf",
        "source_project": "https://github.com/mit-han-lab/pear",
        "notes": "All 95 operator failures were checked at the trial and execution levels. Six with station faults were excluded. Progress labels use reviewed head or wrist images, including around gripper closures. Changing the ruler pose does not imply improved alignment. Approach indicates visual grounding and reaching, with no inference of grasp success. Qualitative AI review, no independent human verification of progress. Group by original evaluation and layout or object. Preserve the action text once and mask unexecuted commands. The Hub includes a three-episode HTML review with compressed images and sampled dialogue.",
        "outcome_tier": "goal_directed_partial",
        "policy_or_agent": "Qwen3.8-27B, PEAR and PEAR-LIBERO_only",
        "task_families": ["Block alignment", "Object pickup"],
        "upstream_hf_revision": "38ca7dbcca6d5eee63cbfc51b6e9c3acf80db9cf",
        "upstream_source_url": "https://huggingface.co/zhuoyang20#datasets",
        "source_hub_id": "6b28bc178ba8e595427ad5cd",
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
ANNOTATIONS_SHA256 = "f5d829c11f6686dcb29fd5855353a401b5054dedc562b6733ad2a0e62e6fa6a1"
INDEX = "index.csv"
HASHES = {
    "episodes.tar": "f4f9d48a2c6363e38ab6e96660da2022bbe739f92f5c3e35871f596b70547ada",
    "index.csv": "46bf51bbf05ffb69a79d60ce0cd73243530ace4a5b625449290731e1c089b08a",
}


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


def catalog(annotations):
    with checked(CACHE, INDEX, HASHES[INDEX]).open(encoding="utf-8-sig") as f:
        for a in csv.DictReader(f):
            if ANNOTATED:
                if a["episode_id"] not in annotations:
                    continue
                if a["outcome"] != "failure":
                    raise ValueError("Outcome changed")
            elif a["outcome"] != "success" or not int(a["images"]):
                continue
            if SOURCE == "ep100":
                layout = a["task"]
                key = a["episode_id"]
            else:
                layout = a["evaluation"] + "/" + (a["layout"] or a["object"])
                key = a["native_episode_id"]
            yield key, layout, a


def convert_selected(selected, annotations):
    specs = (
        json.loads(
            checked(
                CACHE, "action_specs.json", HASHES["action_specs.json"]
            ).read_bytes()
        )
        if SOURCE == "ep100"
        else {}
    )
    groups = defaultdict(dict)
    for key, (_, a) in selected.items():
        groups["episodes.tar"][a["episode_id"]] = key
    for archive, wanted in groups.items():
        with tarfile.open(checked(CACHE, archive, HASHES[archive])) as tar:
            # EP-100 stores images before the JSONL. Read sequentially to avoid repeated gzip seeks.
            images = {}
            episodes = {}
            for m in tar:
                if not m.isfile():
                    continue
                bits = m.name.split("/")
                if m.name == "episodes.jsonl":
                    for a in map(json.loads, tar.extractfile(m)):
                        if a["episode_id"] in wanted:
                            episodes[a["episode_id"]] = a
                elif len(bits) > 2 and bits[1] in wanted:
                    data = tar.extractfile(m).read()
                    if bits[-1] == "episode.json":
                        episodes[bits[1]] = json.loads(data)
                    else:
                        images[m.name] = data
            for uid, key in wanted.items():
                a = episodes[uid]
                if (
                    a["source"]["native_episode_id"]
                    != selected[key][1]["native_episode_id"]
                    or a["result"]["outcome"] != selected[key][1]["outcome"]
                ):
                    raise ValueError(uid)
                if SOURCE == "ep100":
                    a["extras"]["ep100"] = {
                        "action_spec_id": selected[key][1]["action_spec_id"]
                    }
                for e in a["trajectory"]:
                    for b in e.get("content") or []:
                        if b["type"] != "image":
                            continue
                        name = (
                            b["uri"]
                            if SOURCE == "ep100"
                            else f"episodes/{uid}/" + b["uri"]
                        )
                        raw = images[name]
                        path = frame(raw, b.get("sha256"))
                        b["sha256"] = Path(path).stem
                        b["uri"] = path
                if ANNOTATED:
                    row, refs = convert(a, annotations[uid])
                    rows = [row]
                else:
                    rows, refs, layout = convert(a, specs)
                if not refs:
                    raise ValueError(uid)
                if SOURCE == "ep100":
                    for row in rows:
                        row["meta"]["source_episode_ref"] = key
                yield key, rows


if __name__ == "__main__":
    main()
