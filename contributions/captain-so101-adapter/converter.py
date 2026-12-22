"""CaPtain SO-101 code policy traces | Local ShareRUA conversion | MIT
Yijia Fan and the CaPtain team (MMLab, The Chinese University of Hong Kong and NovaXBot) published the source data. ShareRUA Maintainers (StarVLA Community) selected records, implemented the adapter and validated a sample.

Python 3.10+. Install with pip install requests Pillow.
Run converter.py --out review for three samples, --all --out data for the capped set.
Use --source-dir PATH to reuse a local author snapshot. --offline prohibits network access.
Keep original terms and attribution. Never execute recorded commands or actions."""

import argparse, hashlib, io, json, os, re, shutil
from pathlib import Path
from collections import Counter, defaultdict
from urllib.parse import quote
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from PIL import Image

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


def checked(cache, name, expected=None, root=None):
    root = root or ROOT
    if not name or Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name:
        raise ValueError(name)
    path = cache / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    if not path.is_file():
        if OFFLINE:
            raise FileNotFoundError(path)
        headers = {}
        if SOURCE == "acap" and os.getenv("HF_TOKEN") and root == ROOT:
            headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
        with session.get(
            root + quote(name, safe="/"), headers=headers, stream=True, timeout=180
        ) as r:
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


SOURCE = "captain-so101"
REV = "3467b65704986e9e8510e4414940ef19637c76dc"
ROOT = "https://huggingface.co/datasets/YijiaFan/CaPtain-SO101-SFT-Data/resolve/3467b65704986e9e8510e4414940ef19637c76dc/"
SAMPLE = [
    "soarmV1_s61sol0__soarm_sim_105_seed-1300001",
    "soarmV1_s61sol0__soarm_sim_11000_seed-1300001",
    "soarmV1_s61sol0__soarm_sim_11001_seed-1300001",
]
CAP = 10
EXPECTED_COUNT = 555
ANNOTATED = False
SUBMISSION = {
    "schema_version": "sharerua.submission.v1",
    "slug": "captain-so101-adapter",
    "title": "CaPtain SO-101 code policy traces",
    "summary": "The CaPtain teachers controlled a simulated SO-101 in MuJoCo using Python. The 555 retained episodes across 105 task families passed the host success check. The records are request prefixes and can end before the final execution receipt. ShareRUA Maintainers curated this evaluation-only adapter.",
    "benchmark_id": "custom_captain_so101",
    "contribution_type": "public_dataset_conversion",
    "source_track": "native_agentic",
    "cot_source": "native",
    "dataset_split": "eval",
    "training_eligible": False,
    "contributors": [
        {
            "name": "Yijia Fan and the CaPtain team",
            "affiliation": "MMLab, The Chinese University of Hong Kong and NovaXBot",
            "role": "Original data",
        },
        {
            "name": "ShareRUA Maintainers",
            "github": "rua-index",
            "affiliation": "StarVLA Community",
            "role": "Curation, conversion and validation",
        },
    ],
    "hf_dataset_id": "shareRUA/captain-so101-adapter",
    "source_dataset_url": "https://huggingface.co/datasets/YijiaFan/CaPtain-SO101-SFT-Data/tree/3467b65704986e9e8510e4414940ef19637c76dc",
    "license": "MIT",
    "holdout_verified": True,
    "holdout_statement": "All source splits and actor windows are assigned to eval. No training export. Selection by outcome and prior model exposure preclude independent benchmark estimates.",
    "dataset_meta": {
        "data_origin": "public_dataset_conversion",
        "rollout_method": "captain-so101-adapter",
        "cot_pattern": "code_execution_trace",
        "execution_paradigm": "code_as_policy",
        "trace_fidelity": "offline_converted",
        "success_filter": "success_only",
        "declared_total_episodes": 555,
        "environment": "simulation",
        "policy_or_agent": "CaPtain teacher agents",
        "task_families": ["SO-101 manipulation"],
        "source_attribution": "Yijia Fan and the CaPtain team (MMLab, The Chinese University of Hong Kong and NovaXBot) published the source data. ShareRUA Maintainers (StarVLA Community) selected records, implemented the adapter and validated a sample.",
        "source_dataset_name": "YijiaFan/CaPtain-SO101-SFT-Data",
        "source_revision": "3467b65704986e9e8510e4414940ef19637c76dc",
        "source_project": "https://arxiv.org/abs/2610.40799",
        "upstream_hf_dataset_id": "YijiaFan/CaPtain-SO101-SFT-Data",
        "upstream_hf_revision": "3467b65704986e9e8510e4414940ef19637c76dc",
        "upstream_source_url": "https://huggingface.co/datasets/YijiaFan/CaPtain-SO101-SFT-Data/tree/3467b65704986e9e8510e4414940ef19637c76dc",
        "notes": "The original split is SFT. This adapter assigns it to review only. Historical training exposure rules out independent benchmark claims. Preserve native rationales and calls without inferring missing feedback. The upstream card declares MIT and identifies separate model output terms and third-party simulator assets. Check those terms before any other use. Counts refer to candidate source episodes before layout limits. The physical contract covers the sample. The shareRUA repository hosts scripts and metadata only.",
    },
}
CONTRACT = {
    "schema_version": "sharerua.contract.v1",
    "embodiment": "MuJoCo SO-101 with a five-joint arm and hinged gripper",
    "execution_paradigm": "code_as_policy",
    "scope": "The original split is SFT. This adapter assigns it to review only. Historical training exposure rules out independent benchmark claims. Preserve native rationales and calls without inferring missing feedback. The upstream card declares MIT and identifies separate model output terms and third-party simulator assets. Check those terms before any other use.",
    "cameras": [
        {"id": "head", "role": "external"},
        {"id": "wrist", "role": "eye_in_hand"},
    ],
    "state_spec": {
        "coordinate_frame": "robot_base",
        "notes": "EEF position in metres and quaternion wxyz. The origin is at the arm base. X forward, Y left, Z up. Read per-episode head calibration. The wrist camera follows the gripper.",
        "fields": [
            {
                "name": "eef_pose",
                "unit": "m, wxyz",
                "description": "EEF position in metres and quaternion wxyz. The origin is at the arm base. X forward, Y left, Z up. Read per-episode head calibration. The wrist camera follows the gripper.",
            }
        ],
    },
    "action_spec": {
        "coordinate_frame": "robot_base",
        "control_mode": "agent_tool_calls",
        "fields": [],
        "notes": "Persistent Python calls to the robot API including observe, move_to and finish. A request can execute multiple operations. Preserve the API units and gripper arguments.",
        "interface": "Variable-length programs and tool arguments. No fixed numeric action dimension.",
    },
    "runtime_spec": {
        "action_granularity": "mixed",
        "active_vision_tools": True,
        "helper_api_doc": "Persistent Python calls to the robot API including observe, move_to and finish. A request can execute multiple operations. Preserve the API units and gripper arguments.",
    },
}
INDEX_SHA = "f693ee6d917342eac22245d9ff3c83a00e81ba3a355dfa29f2323880d37bcabd"


def catalog(annotations):
    with checked(CACHE, "metadata/episodes.jsonl", INDEX_SHA).open() as f:
        for r in map(json.loads, f):
            if (
                r["kept"]
                and r["host_final_success"]
                and r["agent_finished"]
                and not r["false_finish"]
            ):
                yield r["episode"], f"{r['family']}/{r['seed']}", r


def stream():
    name = "data/sft.jsonl"
    if (CACHE / name).exists() or OFFLINE:
        with checked(CACHE, name).open("rb") as f:
            yield from f
    else:
        with session.get(ROOT + name, stream=True, timeout=180) as r:
            r.raise_for_status()
            yield from r.iter_lines(chunk_size=262144)


def convert_selected(selected, annotations):
    # Contexts can be compacted. Keep the original response to each request,
    # attaching its first recorded tool result, even when later requests omit it.
    history = defaultdict(list)
    counts = Counter()
    completed = set()
    for line in stream():
        a = json.loads(line)
        key = a["meta"]["episode"]
        if key not in selected:
            continue
        layout, r = selected[key]
        history[key].append(a)
        counts[key] += 1
        if counts[key] < r["rows"]:
            continue
        messages = []
        turns = history.pop(key)
        responses = {}
        for turn in turns:
            for m in turn["messages"]:
                if m["role"] == "tool":
                    responses.setdefault(m["tool_call_id"], m)
        sequence = turns[0]["messages"][:-1]
        for j, turn in enumerate(turns):
            src = turn["messages"]
            if j:
                extra = []
                for item in reversed(src[:-1]):
                    if item["role"] != "user":
                        break
                    extra.append(item)
                sequence.extend(reversed(extra))
            reply = src[-1]
            if reply["role"] != "assistant":
                raise ValueError(turn["id"])
            sequence.append(reply)
            for c in reply.get("tool_calls") or []:
                if c["id"] in responses:
                    sequence.append(responses[c["id"]])
        for m in sequence:
            if m["role"] == "system":
                if "# TASK.md" in m["content"]:
                    m["content"] = m["content"].split("# TASK.md", 1)[1].strip()
                else:
                    continue
            if m["role"] == "user" and str(m["content"]).lstrip().startswith(
                "<environment_context>"
            ):
                continue
            if isinstance(m["content"], list):
                for b in m["content"]:
                    if b["type"] == "image":
                        name = b["image"]
                        if not name.startswith("images/episodes/" + key + "/"):
                            raise ValueError(name)
                        b["image"] = frame(checked(CACHE, name).read_bytes())
            messages.append(m)
        text = json.dumps(messages, ensure_ascii=False)
        text = re.sub(r"/captain/runs/[^/\s]+/[^/\s]+/workspace", "/workspace", text)
        text = re.sub(r"/(?:home|Users|root)/[\w.-]+/", "/session/", text)
        messages = json.loads(text)
        names = {
            c["id"]: c["function"]["name"]
            for m in messages
            for c in m.get("tool_calls") or []
        }
        failed = set()
        for m in messages:
            if m["role"] == "tool":
                m["name"] = names[m["tool_call_id"]]
                if re.search(
                    r"(?:Traceback \(most recent call last\)|Cell \d+ failed|gate rejected)",
                    str(m["content"]),
                    re.I,
                ):
                    failed.add(m["tool_call_id"])
        targets = [
            i
            for i, m in enumerate(messages)
            if m.get("tool_calls")
            and not any(c["id"] in failed for c in m["tool_calls"])
        ]
        if not any(t["images"] for t in turns) or not a["meta"]["host_final_success"]:
            raise ValueError(key)
        meta = dict(
            episode_id=key,
            source_episode_ref=key,
            split="eval",
            suite_or_task=r["family"],
            layout_id=layout,
            success=True,
            success_evidence="Host final success and agent finish",
            model=r["model"],
            seed=r["seed"],
            gate_rejections=r["gate_rejections"],
            source_split="sft",
        )
        yield (
            key,
            [
                dict(
                    uid=key,
                    messages=messages,
                    tools=a["tools"],
                    supervise=targets,
                    meta=meta,
                )
            ],
        )
        completed.add(key)
        if completed == selected.keys():
            break


if __name__ == "__main__":
    main()
