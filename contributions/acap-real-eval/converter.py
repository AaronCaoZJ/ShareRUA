"""ACAP real robot coordination traces | Local ShareRUA conversion | CC-BY-4.0
Zexin He and the ACAP team (S-Lab, Nanyang Technological University, University of Oxford and ACE Robotics) published the source data. ShareRUA Maintainers (StarVLA Community) selected the evaluation subset and implemented the reader.
Access requires author approval. Set HF_TOKEN for an approved account, or use --source-dir with an authorized snapshot. Direct archive verification is pending. The reference sample predates this reader.
Python 3.10+. Install with pip install requests Pillow.
Run converter.py --out review for three samples, --all --out data for the capped set.
Use --source-dir PATH to reuse a local author snapshot. --offline prohibits network access.
Keep original terms and attribution. Never execute recorded commands or actions."""

import argparse, base64, hashlib, io, json, os, re, tarfile, shutil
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


SOURCE = "acap"
REV = "d8062d5c1873ebdabab7626c105b1a4493f587db"
ROOT = "https://huggingface.co/datasets/zxhezexin/acap-rollout-dataset/resolve/d8062d5c1873ebdabab7626c105b1a4493f587db/"
SAMPLE = [
    "repeated_trials/agilex-pipers-insert-flowers-vase-singleton_2026-10-13T05-40-58-176Z.tar.gz",
    "repeated_trials/agilex-pipers-milk-brick-adaptive_2026-10-16T09-07-54-900Z.tar.gz",
    "repeated_trials/agilex-pipers-milk-brick-singleton_2026-10-16T12-54-22-143Z.tar.gz",
]
CAP = 20
EXPECTED_COUNT = 135
ANNOTATED = False
SUBMISSION = {
    "schema_version": "sharerua.submission.v1",
    "slug": "acap-real-eval",
    "title": "ACAP real robot coordination traces",
    "summary": "ACAP compares asynchronous coordination, fixed delegation and direct control on physical Piper and Galaxea robots. All 135 source-reported completions fit the physical setup limit. Each trial counts once across actor windows. ShareRUA Maintainers curated this evaluation-only adapter.",
    "benchmark_id": "custom_acap_real",
    "contribution_type": "public_dataset_conversion",
    "source_track": "native_agentic",
    "cot_source": "native",
    "dataset_split": "eval",
    "training_eligible": False,
    "contributors": [
        {
            "name": "Zexin He and the ACAP team",
            "affiliation": "S-Lab, Nanyang Technological University, University of Oxford and ACE Robotics",
            "role": "Original data",
        },
        {
            "name": "ShareRUA Maintainers",
            "github": "rua-index",
            "affiliation": "StarVLA Community",
            "role": "Curation, conversion and validation",
        },
    ],
    "hf_dataset_id": "shareRUA/acap-real-eval",
    "source_dataset_url": "https://huggingface.co/datasets/zxhezexin/acap-rollout-dataset/tree/d8062d5c1873ebdabab7626c105b1a4493f587db",
    "license": "CC-BY-4.0",
    "holdout_verified": True,
    "holdout_statement": "All source splits and actor windows are assigned to eval. No training export. Selection by outcome and prior model exposure preclude independent benchmark estimates.",
    "dataset_meta": {
        "data_origin": "public_dataset_conversion",
        "rollout_method": "acap-real-eval",
        "cot_pattern": "tool_use_trace",
        "execution_paradigm": "hierarchical_harness",
        "trace_fidelity": "offline_converted",
        "success_filter": "success_only",
        "declared_total_episodes": 135,
        "environment": "real",
        "policy_or_agent": "ACAP, Direct and Fixed Delegation",
        "task_families": ["Parallel", "Parallel-Sequential", "Collaborative"],
        "source_attribution": "Zexin He and the ACAP team (S-Lab, Nanyang Technological University, University of Oxford and ACE Robotics) published the source data. ShareRUA Maintainers (StarVLA Community) selected the evaluation subset and implemented the reader.",
        "source_dataset_name": "zxhezexin/acap-rollout-dataset",
        "source_revision": "d8062d5c1873ebdabab7626c105b1a4493f587db",
        "source_project": "https://projects.zxhezexin.com/acap/",
        "upstream_hf_dataset_id": "zxhezexin/acap-rollout-dataset",
        "upstream_hf_revision": "d8062d5c1873ebdabab7626c105b1a4493f587db",
        "upstream_source_url": "https://huggingface.co/datasets/zxhezexin/acap-rollout-dataset/tree/d8062d5c1873ebdabab7626c105b1a4493f587db",
        "notes": "The historical source index listed 135 policy-reported completions across 30 platform/task groups. The largest group had 17 trials. Exclude failed and unknown outcomes. Three historical review trials cover two Direct runs and one ACAP run on dual Piper arms. The direct reader checks the recorded outcome, summary and actor-specific SDK conversations. Approval from the source authors is required. Direct verification against the gated archive is pending.",
        "outcome_tier": "success_complete",
    },
}
CONTRACT = {
    "schema_version": "sharerua.contract.v1",
    "embodiment": "Dual AgileX Piper arms in the review subset",
    "execution_paradigm": "hierarchical_harness",
    "scope": "Three historical review trials cover two Direct runs and one ACAP run on dual Piper arms. The direct reader checks the recorded outcome, summary and actor-specific SDK conversations. Approval from the source authors is required. Direct verification against the gated archive is pending.",
    "cameras": [
        {"id": "front", "role": "external"},
        {"id": "wrist_left", "role": "eye_in_hand"},
        {"id": "wrist_right", "role": "eye_in_hand"},
    ],
    "state_spec": {
        "coordinate_frame": "separate arm bases in review sample",
        "notes": "Each arm has six revolute joints in radians. Cartesian poses use metres and fixed-axis XYZ angles in radians. Use the recorded calibration before relating arm frames.",
        "fields": [
            {
                "name": "eef_pose",
                "unit": "m, rad",
                "description": "Each arm has six revolute joints in radians. Cartesian poses use metres and fixed-axis XYZ angles in radians. Use the recorded calibration before relating arm frames.",
            }
        ],
    },
    "action_spec": {
        "coordinate_frame": "separate arm bases in review sample",
        "control_mode": "agent_tool_calls",
        "fields": [],
        "notes": "ACE exec and wait calls carry programs and coordination messages. Retain native gripper commands and feedback in the source units. Interpret each platform through its own observation and tool definitions.",
        "interface": "Variable-length programs and tool arguments. No fixed numeric action dimension.",
    },
    "runtime_spec": {
        "action_granularity": "mixed",
        "active_vision_tools": True,
        "helper_api_doc": "ACE exec and wait calls carry programs and coordination messages. Retain native gripper commands and feedback in the source units. Interpret each platform through its own observation and tool definitions.",
    },
}


def catalog(annotations):
    # The authors provide the same index as JSONL and as two Parquet files.
    with checked(CACHE, "manifest.jsonl").open() as f:
        for r in map(json.loads, f):
            if r["outcome"] == "completed":
                yield r["archive_path"], r["platform"] + "/" + r["task"], r


def blocks(value):
    if isinstance(value, str):
        if value.lstrip().startswith("["):
            try:
                seq = json.loads(value)
                if (
                    isinstance(seq, list)
                    and seq
                    and all(
                        isinstance(x, dict)
                        and x.get("type")
                        in ("input_text", "input_image", "text", "image_url", "image")
                        for x in seq
                    )
                ):
                    yield from blocks(seq)
                    return
            except json.JSONDecodeError:
                pass
        yield dict(type="text", text=value)
        return
    if isinstance(value, dict):
        value = [value]
    for b in value or []:
        if isinstance(b, str):
            yield dict(type="text", text=b)
            continue
        if b.get("type") in ("input_image", "image_url", "image"):
            url = b.get("image_url") or b.get("url") or b.get("data") or ""
            if isinstance(url, dict):
                url = url["url"]
            if url.startswith("data:image/"):
                url = url.split(",", 1)[1]
            if not url:
                raise ValueError("Empty SDK image")
            yield dict(type="image", image=frame(base64.b64decode(url, validate=True)))
        elif b.get("text"):
            yield dict(type="text", text=b["text"])


def sdk(stream):
    events = []
    prompt = None
    for line in stream:
        rec = json.loads(line)
        p = rec.get("payload") or {}
        if rec["type"] == "session_meta":
            instructions = p.get("base_instructions") or {}
            prompt = (
                instructions.get("text")
                if isinstance(instructions, dict)
                else instructions
            )
        if rec["type"] != "response_item":
            continue
        typ = p.get("type")
        if typ == "message" and p.get("role") in ("user", "assistant"):
            body = list(blocks(p.get("content")))
            if not body:
                continue
            if p["role"] == "user":
                if len(body) == 1 and body[0].get("text", "").strip().startswith(
                    "<environment_context>"
                ):
                    continue
                msg = dict(role="user", content=body)
            else:
                msg = dict(
                    role="assistant", content="".join(b.get("text", "") for b in body)
                )
        elif typ in ("custom_tool_call", "function_call"):
            params = (
                p.get("arguments")
                if typ == "function_call"
                else dict(input=p.get("input", ""))
            )
            fn = dict(
                name=p["name"],
                arguments=params if isinstance(params, str) else json.dumps(params),
            )
            msg = dict(
                role="assistant",
                content="",
                tool_calls=[dict(id=p["call_id"], type="function", function=fn)],
            )
        elif typ in ("custom_tool_call_output", "function_call_output"):
            msg = dict(
                role="tool",
                content=list(blocks(p.get("output"))),
                tool_call_id=p["call_id"],
            )
        else:
            continue
        events.append((rec.get("timestamp"), msg))
    return prompt, events


def archive_rows(path, key, layout, r):
    actors = defaultdict(list)
    prompts = {}
    manifest = outcome = None
    with tarfile.open(path, "r:gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            name = m.name.removeprefix("./")
            match = re.search(r"(?:^|/)agents/([^/]+)/sdk-sessions/.*\.jsonl$", name)
            if match:
                who = match[1]
                prompt, events = sdk(tar.extractfile(m))
                if prompt:
                    prompts[who] = prompt
                actors[who].extend(events)
            elif (
                name.endswith(("manifest.json", "outcome.json"))
                and len(Path(name).parts) <= 2
            ):
                info = json.load(tar.extractfile(m))
                if "instruction" in info:
                    manifest = info
                if "outcome" in info:
                    outcome = info
    if (
        not manifest
        or not outcome
        or outcome.get("outcome") != "completed"
        or not outcome.get("summary")
    ):
        raise ValueError("Unverified outcome: " + key)
    rows = []
    for who, events in sorted(actors.items()):
        msgs = []
        times = []
        names = {}
        targets = {}
        counted = []
        if prompts.get(who):
            msgs.append(dict(role="system", content=prompts[who]))
        for ts, m in sorted(events, key=lambda e: e[0] or ""):
            if m.get("tool_calls"):
                c = m["tool_calls"][0]
                names[c["id"]] = c["function"]["name"]
                targets[c["id"]] = len(msgs)
            if m["role"] == "tool":
                cid = m["tool_call_id"]
                m["name"] = names[cid]
                if not any(
                    re.match(
                        r"(?im)^(?:exit=[1-9]|Traceback|Script failed|Cell \d+ failed)",
                        b.get("text", ""),
                    )
                    for b in m["content"]
                ):
                    counted.append(targets[cid])
            times.append([len(msgs), ts])
            msgs.append(m)
        if not counted or not any(
            b.get("type") == "image"
            for m in msgs
            if isinstance(m["content"], list)
            for b in m["content"]
        ):
            continue
        data = re.sub(
            r"/tmp/ace-agent-[A-Za-z0-9_-]+",
            "/session",
            json.dumps(msgs, ensure_ascii=False),
        )
        data = re.sub(r"/(?:home|Users|root)/[\w.-]+/", "/session/", data)
        meta = dict(
            episode_id=Path(key).name.removesuffix(".tar.gz"),
            source_episode_ref=key,
            split="eval",
            suite_or_task=r["task"],
            layout_id=layout,
            success=True,
            success_evidence="Matching manifest and native outcome with recorded completion summary",
            platform=r["platform"],
            policy=r["policy"],
            source_actor_id=who,
            source_timeline=times,
            context_fidelity="reconstructed",
        )
        rows.append(
            dict(
                uid=meta["episode_id"] + "-" + who,
                messages=json.loads(data),
                supervise=sorted(set(counted)),
                meta=meta,
            )
        )
    if not rows:
        raise ValueError("Missing visual SDK conversations in " + key)
    return rows


def convert_selected(selected, annotations):
    for key, (layout, r) in selected.items():
        path = checked(CACHE, key, r["archive_sha256"])
        yield key, archive_rows(path, key, layout, r)


if __name__ == "__main__":
    main()
