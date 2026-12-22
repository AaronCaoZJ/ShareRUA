"""Robocurve real robot evaluations | Local ShareRUA conversion | MIT
Robocurve (Robocurve, Inc.) published the original data. ShareRUA Maintainers (StarVLA Community) curated the subset, implemented the adapter and validated the sample.
Use the official Robocurve run index and trial logs. Keep the original cohort by native ID.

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
Python 3.10+. Install with pip install requests Pillow.
Run converter.py --out review for three samples, --all --out data for the capped set.
Use --source-dir PATH to reuse a local author snapshot. --offline prohibits network access.
Keep original terms and attribution. Never execute recorded commands or actions."""

import argparse, base64, hashlib, io, json, os, re, shutil
from pathlib import Path
from collections import Counter, defaultdict
from urllib.parse import quote, urljoin, urlparse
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


SOURCE = "robocurve"
REV = "runs.13c99d48cc26"
ROOT = "https://robocurve.org/"
SAMPLE = [
    "datacenterbench-omen-2_rig-4_adhoc_2d34674f",
    "datacenterbench-omen-2_rig-4_adhoc_4ba9faca",
    "datacenterbench-omen-2_rig-4_adhoc_cfa4a8e5",
]
CAP = 20
EXPECTED_COUNT = 360
ANNOTATED = False
SUBMISSION = {
    "schema_version": "sharerua.submission.v1",
    "slug": "robocurve-real-eval",
    "title": "Robocurve real robot evaluations",
    "summary": "Real robots follow tool calls and coding-agent instructions. The converter selects 360 successful trials across 49 physical setups for evaluation. ShareRUA Maintainers curated this evaluation-only adapter.",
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
            "role": "Curation, conversion and validation",
        },
    ],
    "hf_dataset_id": "shareRUA/robocurve-real-eval",
    "source_dataset_url": "https://robocurve.org/all-runs/",
    "license": "MIT",
    "holdout_verified": True,
    "holdout_statement": "All selected trials and their context windows remain in eval. No training rows are exported. Success filtering precludes estimating benchmark success rates.",
    "dataset_meta": {
        "data_origin": "public_dataset_conversion",
        "rollout_method": "robocurve-real-eval",
        "cot_pattern": "tool_use_trace",
        "execution_paradigm": "hybrid",
        "trace_fidelity": "offline_converted",
        "success_filter": "success_only",
        "declared_total_episodes": 360,
        "environment": "real",
        "source_attribution": "Robocurve (Robocurve, Inc.) published the original data. ShareRUA Maintainers (StarVLA Community) curated the subset, implemented the adapter and validated the sample.",
        "source_dataset_name": "https://robocurve.org/all-runs/",
        "source_revision": "runs.13c99d48cc26",
        "source_project": "https://robocurve.org/all-runs/",
        "notes": "Of 489 successes, 129 exceed the limit of 20 per benchmark, rig and task. For 63 records without a rig field the adapter recovers the explicit hardware identifier from the native RoboDojo ID. It ignores the run suffix. Coding traces retain the source prompt with local paths normalized. No separate monitoring video is used. Partial trials are handled separately. The review sample covers three DataCenterBench YAM trials. The contract describes the review sample. The Hub hosts only the adapter, documentation and metadata.",
        "outcome_tier": "success_complete",
        "policy_or_agent": "Robocurve robot and coding agents",
        "task_families": [
            "DataCenterBench",
            "RoboDojo RC",
            "Simple Tasks",
            "Six Easy Tasks",
        ],
        "upstream_source_url": "https://robocurve.org/all-runs/runs.13c99d48cc26.json",
    },
}
CONTRACT = {
    "schema_version": "sharerua.contract.v1",
    "embodiment": "Two YAM arms on DataCenterBench rigs",
    "execution_paradigm": "hybrid",
    "scope": "Review covers three DataCenterBench YAM trials. The rig and task define a conservative setup group. Preserve inline motion notes and execution receipts. Excludes separate monitoring videos.",
    "cameras": [
        {"id": "top_cam", "role": "observation"},
        {"id": "left_cam", "role": "observation"},
        {"id": "right_cam", "role": "observation"},
    ],
    "state_spec": {
        "coordinate_frame": "individual arm bases",
        "notes": "Positions in m, rotations in rad relative to trial start. X forward, Y left, Z up in each arm base. Gripper 0 closed to 1 open.",
        "fields": [
            {
                "name": "eef_state",
                "unit": "m, rad, normalized opening",
                "description": "Positions in m, rotations in rad relative to trial start. X forward, Y left, Z up in each arm base. Gripper 0 closed to 1 open.",
            }
        ],
    },
    "action_spec": {
        "coordinate_frame": "individual arm bases",
        "control_mode": "agent_tool_calls",
        "fields": [],
        "notes": "Absolute Cartesian targets in the sample. Unspecified axes hold. Different rigs may use other controllers, refer to each system prompt and tool schema.",
        "interface": "Variable-size assistant.tool_calls governed by the supplied function schemas. There is no fixed action vector.",
    },
    "runtime_spec": {
        "action_granularity": "mixed",
        "active_vision_tools": True,
        "helper_api_doc": "Each dialogue carries the tools available to the model. Preserve the original tool definitions and read the system prompt before interpreting commands.",
    },
}
COHORT = {
    "datacenterbench-omen-2_rig-4_adhoc_2d34674f": ["omen-2_rig-4", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_4ba9faca": ["omen-2_rig-4", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_cfa4a8e5": ["omen-2_rig-4", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_6a6d64d4": ["omen_rig-1", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_2fd1a0c7": ["omen_rig-6", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_504c12b8": ["omen_rig-6", 1, None, []],
    "luna-omen_rig-1_adhoc_ec197e06": ["omen_rig-1", 1, None, []],
    "rdc-claude-code-068eb172": ["rig-6", 1, None, []],
    "rdc-claude-code-08aa0ffd": ["rig-3", 1, None, []],
    "rdc-claude-code-0981a0db": ["rig-4", 1, None, []],
    "rdc-claude-code-0aea780f": ["rig-5", 1, None, []],
    "rdc-claude-code-0f5ddcdc": ["rig-6", 1, None, []],
    "rdc-claude-code-1497d880": ["rig-4", 1, None, []],
    "rdc-claude-code-188d5dda": ["rig-2", 1, None, []],
    "rdc-claude-code-2250b8ae": ["rig-6", 1, None, []],
    "rdc-claude-code-25e4b6e8": ["rig-3", 1, None, []],
    "rdc-claude-code-263e76c7": ["rig-1", 1, None, []],
    "rdc-claude-code-2e18ddd7": ["rig-5", 1, None, []],
    "rdc-claude-code-2e9b960f": ["rig-6", 1, None, []],
    "rdc-claude-code-2e9d3696": ["rig-2", 1, None, []],
    "rdc-claude-code-3092692b": ["rig-2", 1, None, []],
    "rdc-claude-code-33aa54eb": ["rig-2", 1, None, []],
    "rdc-claude-code-34104d7f": ["rig-1", 1, None, []],
    "rdc-claude-code-35264156": ["rig-4", 1, None, []],
    "rdc-claude-code-3b0ba777": ["rig-6", 1, None, []],
    "rdc-claude-code-3d0aa83b": ["rig-3", 1, None, []],
    "rdc-claude-code-405914ca": ["rig-4", 1, None, []],
    "rdc-claude-code-456ae01d": ["rig-5", 1, None, []],
    "rdc-claude-code-4c98193a": ["rig-2", 1, None, []],
    "rdc-claude-code-5a4bc5a3": ["rig-4", 1, None, []],
    "rdc-claude-code-5ad7b81e": ["rig-5", 1, None, []],
    "rdc-claude-code-5b34a110": ["rig-2", 1, None, []],
    "rdc-claude-code-5c512769": ["rig-2", 1, None, []],
    "rdc-claude-code-5fa51077": ["rig-2", 1, None, []],
    "rdc-claude-code-69544ace": ["rig-6", 1, None, []],
    "rdc-claude-code-6a410ef7": ["rig-6", 1, None, []],
    "rdc-claude-code-6e9f4615": ["rig-6", 1, None, []],
    "rdc-claude-code-718daa81": ["rig-3", 1, None, []],
    "rdc-claude-code-7394d1af": ["rig-6", 1, None, []],
    "rdc-claude-code-75699976": ["rig-3", 1, None, []],
    "rdc-claude-code-759695e1": ["rig-6", 1, None, []],
    "rdc-claude-code-7a00ab77": ["rig-2", 1, None, []],
    "rdc-claude-code-7c3d8b10": ["rig-2", 1, None, []],
    "rdc-claude-code-7ed5e4c8": ["rig-6", 1, None, []],
    "rdc-claude-code-7ee913cf": ["rig-5", 1, None, []],
    "rdc-claude-code-8499ac85": ["rig-4", 1, None, []],
    "rdc-claude-code-8585af28": ["rig-2", 1, None, []],
    "rdc-claude-code-871cd34a": ["rig-3", 1, None, []],
    "rdc-claude-code-89dda24f": ["rig-4", 1, None, []],
    "rdc-claude-code-8cdc9227": ["rig-4", 1, None, []],
    "rdc-claude-code-8fc104ff": ["rig-3", 1, None, []],
    "rdc-claude-code-928282ac": ["rig-5", 1, None, []],
    "rdc-claude-code-9473364f": ["rig-5", 1, None, []],
    "rdc-claude-code-a5712eb2": ["rig-2", 1, None, []],
    "rdc-claude-code-aa7d2c53": ["rig-6", 1, None, []],
    "rdc-claude-code-ab6a98ad": ["rig-6", 1, None, []],
    "rdc-claude-code-ac3c2b7f": ["rig-6", 1, None, []],
    "rdc-claude-code-b10b13fa": ["rig-3", 1, None, []],
    "rdc-claude-code-b16e11db": ["rig-4", 1, None, []],
    "rdc-claude-code-b573010d": ["rig-2", 1, None, []],
    "rdc-claude-code-bb334663": ["rig-1", 1, None, []],
    "rdc-claude-code-bd2c97a3": ["rig-6", 1, None, []],
    "rdc-claude-code-c402b427": ["rig-6", 1, None, []],
    "rdc-claude-code-cd242c7a": ["rig-6", 1, None, []],
    "rdc-claude-code-cef0c7d9": ["rig-2", 1, None, []],
    "rdc-claude-code-d36a5441": ["rig-3", 1, None, []],
    "rdc-claude-code-d40692ee": ["rig-6", 1, None, []],
    "rdc-claude-code-d5e263f9": ["rig-3", 1, None, []],
    "rdc-claude-code-e1f391cd": ["rig-2", 1, None, []],
    "rdc-claude-code-e5797a59": ["rig-5", 1, None, []],
    "rdc-claude-code-ef531b76": ["rig-3", 1, None, []],
    "rdc-claude-code-f02b0425": ["rig-2", 1, None, []],
    "rdc-claude-code-f35823de": ["rig-5", 1, None, []],
    "rdc-claude-code-f6de3a60": ["rig-6", 1, None, []],
    "rdc-claude-code-f91901d0": ["rig-6", 1, None, []],
    "rdc-claude-code-fa29b2ac": ["rig-4", 1, None, []],
    "rdc-claude-code-fbdc183a": ["rig-4", 1, None, []],
    "rdc-claude-code-fe20fc37": ["rig-6", 1, None, []],
    "rdc-codex-078f7ddf": ["rig-2", 1, None, []],
    "rdc-codex-0da3b684": ["rig-2", 1, None, []],
    "rdc-codex-0edcb3f8": ["rig-4", 1, None, []],
    "rdc-codex-0f1d9b17": ["rig-5", 1, None, []],
    "rdc-codex-0fd508ea": ["rig-4", 1, None, []],
    "rdc-codex-1226ca22": ["rig-1", 1, None, []],
    "rdc-codex-1788ab89": ["rig-4", 1, None, []],
    "rdc-codex-17d60317": ["rig-2", 1, None, []],
    "rdc-codex-1882676a": ["rig-4", 1, None, []],
    "rdc-codex-1c0376f0": ["rig-4", 1, None, []],
    "rdc-codex-1d4b2520": ["rig-3", 1, None, []],
    "rdc-codex-2039364a": ["rig-1", 1, None, []],
    "rdc-codex-216c0f33": ["rig-2", 1, None, []],
    "rdc-codex-225fe09c": ["rig-2", 1, None, []],
    "rdc-codex-259ff1fc": ["rig-4", 1, None, []],
    "rdc-codex-25b6bdc9": ["rig-6", 1, None, []],
    "rdc-codex-29a84dd8": ["rig-5", 1, None, []],
    "rdc-codex-2db416c1": ["rig-5", 1, None, []],
    "rdc-codex-2db663b1": ["rig-1", 1, None, []],
    "rdc-codex-33213ca0": ["rig-5", 1, None, []],
    "rdc-codex-37d68b10": ["rig-5", 1, None, []],
    "rdc-codex-3fb28dca": ["rig-5", 1, None, []],
    "rdc-codex-41aebd3e": ["rig-3", 1, None, []],
    "rdc-codex-432c34d0": ["rig-5", 1, None, []],
    "rdc-codex-4853cf6a": ["rig-2", 1, None, []],
    "rdc-codex-4a2c602f": ["rig-5", 1, None, []],
    "rdc-codex-568dffca": ["rig-2", 1, None, []],
    "rdc-codex-5944f9c4": ["rig-1", 1, None, []],
    "rdc-codex-5af8c87e": ["rig-4", 1, None, []],
    "rdc-codex-5c374a12": ["rig-4", 1, None, []],
    "rdc-codex-5e0674b3": ["rig-2", 1, None, []],
    "rdc-codex-610fae1a": ["rig-2", 1, None, []],
    "rdc-codex-64d1e699": ["rig-2", 1, None, []],
    "rdc-codex-662bf28a": ["rig-4", 1, None, []],
    "rdc-codex-6f286297": ["rig-4", 1, None, []],
    "rdc-codex-76bb7770": ["rig-3", 1, None, []],
    "rdc-codex-7715fb96": ["rig-2", 1, None, []],
    "rdc-codex-7a33c6e8": ["rig-6", 1, None, []],
    "rdc-codex-7e34df04": ["rig-3", 1, None, []],
    "rdc-codex-7e860c61": ["rig-4", 1, None, []],
    "rdc-codex-7ea91672": ["rig-4", 1, None, []],
    "rdc-codex-7ef319a8": ["rig-3", 1, None, []],
    "rdc-codex-7ffa1774": ["rig-4", 1, None, []],
    "rdc-codex-823734a1": ["rig-1", 1, None, []],
    "rdc-codex-82cd83fd": ["rig-6", 1, None, []],
    "rdc-codex-83216092": ["rig-5", 1, None, []],
    "rdc-codex-84712c8d": ["rig-5", 1, None, []],
    "rdc-codex-857e0094": ["rig-3", 1, None, []],
    "rdc-codex-86d1dd8d": ["rig-5", 1, None, []],
    "rdc-codex-87a62e72": ["rig-5", 1, None, []],
    "rdc-codex-87e2b687": ["rig-6", 1, None, []],
    "rdc-codex-89676eee": ["rig-4", 1, None, []],
    "rdc-codex-8ba6e9cb": ["rig-4", 1, None, []],
    "rdc-codex-8f25ff02": ["rig-2", 1, None, []],
    "rdc-codex-8f9ada89": ["rig-5", 1, None, []],
    "rdc-codex-929f5f09": ["rig-5", 1, None, []],
    "rdc-codex-941c263f": ["rig-5", 1, None, []],
    "rdc-codex-981166db": ["rig-4", 1, None, []],
    "rdc-codex-997ef719": ["rig-2", 1, None, []],
    "rdc-codex-99dd9aad": ["rig-2", 1, None, []],
    "rdc-codex-9c69abfa": ["rig-6", 1, None, []],
    "rdc-codex-a734476b": ["rig-4", 1, None, []],
    "rdc-codex-aa4f8b48": ["rig-2", 1, None, []],
    "rdc-codex-b039fc9f": ["rig-5", 1, None, []],
    "rdc-codex-b09670c6": ["rig-4", 1, None, []],
    "rdc-codex-b229c8d0": ["rig-3", 1, None, []],
    "rdc-codex-b395a6b8": ["rig-3", 1, None, []],
    "rdc-codex-b4e9f14e": ["rig-4", 1, None, []],
    "rdc-codex-ba25ebed": ["rig-6", 1, None, []],
    "rdc-codex-be0d67e5": ["rig-5", 1, None, []],
    "rdc-codex-be5bba5f": ["rig-4", 1, None, []],
    "rdc-codex-bf9648a4": ["rig-3", 1, None, []],
    "rdc-codex-c4b7af0b": ["rig-5", 1, None, []],
    "rdc-codex-c5a45e6e": ["rig-3", 1, None, []],
    "rdc-codex-c668edc5": ["rig-2", 1, None, []],
    "rdc-codex-c7ced7e2": ["rig-4", 1, None, []],
    "rdc-codex-cad1f8ae": ["rig-3", 1, None, []],
    "rdc-codex-cbf81d3a": ["rig-2", 1, None, []],
    "rdc-codex-cd41b342": ["rig-1", 1, None, []],
    "rdc-codex-ce9dc077": ["rig-5", 1, None, []],
    "rdc-codex-cfe52e0f": ["rig-2", 1, None, []],
    "rdc-codex-cff5e247": ["rig-4", 1, None, []],
    "rdc-codex-d1032591": ["rig-4", 1, None, []],
    "rdc-codex-d5680c9c": ["rig-6", 1, None, []],
    "rdc-codex-d6b4b17d": ["rig-6", 1, None, []],
    "rdc-codex-db351cd8": ["rig-4", 1, None, []],
    "rdc-codex-de084e49": ["rig-4", 1, None, []],
    "rdc-codex-dea5fa77": ["rig-4", 1, None, []],
    "rdc-codex-dfc69f31": ["rig-6", 1, None, []],
    "rdc-codex-dfcba752": ["rig-2", 1, None, []],
    "rdc-codex-e15f51a3": ["rig-4", 1, None, []],
    "rdc-codex-e6538c8c": ["rig-4", 1, None, []],
    "rdc-codex-e6cc5598": ["rig-6", 1, None, []],
    "rdc-codex-ed600e08": ["rig-6", 1, None, []],
    "rdc-codex-f0ad2fd3": ["rig-4", 1, None, []],
    "rdc-codex-f355e874": ["rig-5", 1, None, []],
    "rdc-codex-f4ae0df4": ["rig-2", 1, None, []],
    "rdc-codex-f67d1f4f": ["rig-4", 1, None, []],
    "rdc-codex-f8086fcf": ["rig-5", 1, None, []],
    "rdc-codex-f9e8b354": ["rig-3", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_08c7a4bd": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_0b706ee9": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_205c47ef": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_277cdc8c": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_35754f0e": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_5cdec745": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_603df35e": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_6515d7e6": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_acad237d": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_bb24f892": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_c1a27c45": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_c77636f0": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_c8da0728": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_d454cb95": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_f0e315ee": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_f37e96f9": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_f3c4e048": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_011a6b86": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_2f0933ca": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_3a3ace65": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_448ef88c": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_45f6f334": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_4c457bde": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_5b2dffb6": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_62fcd80c": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_650231b5": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_6553dd8d": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_82fb5a5f": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_9b3bc53c": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_a65f6004": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_aaf92014": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_b9d3cc79": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_d1b83655": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_dc5b99e8": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_dd465d0a": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_e1dba747": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_e3503497": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_f9540f9f": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_fafe5fb4": ["omen_rig-2", 1, None, []],
    "set-codex63-02da171d": ["rig-5", 1, None, []],
    "set-codex63-7bad775e": ["rig-5", 1, None, []],
    "simple-omen-2_rig-4_adhoc_00a0b5cd": ["omen-2_rig-4", 1, None, []],
    "simple-omen-2_rig-4_adhoc_24be2c39": ["omen-2_rig-4", 1, None, []],
    "simple-omen-2_rig-4_adhoc_6887ff5f": ["omen-2_rig-4", 1, None, []],
    "simple-omen-2_rig-4_adhoc_bacad1d8": ["omen-2_rig-4", 1, None, []],
    "simple-omen-2_rig-4_adhoc_c8345561": ["omen-2_rig-4", 1, None, []],
    "simple-omen-2_rig-4_adhoc_cd182af0": ["omen-2_rig-4", 1, None, []],
    "simple-omen-2_rig-4_adhoc_da5c30e4": ["omen-2_rig-4", 1, None, []],
    "simple-omen-2_rig-4_adhoc_228ff904": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen_rig-2_adhoc_42ab9220": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_0d7d763d": ["omen_rig-2", 1, None, []],
    "simple-omen-2_rig-4_adhoc_843a70f2": ["omen-2_rig-4", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_75d8da20": ["omen-2_rig-4", 1, None, []],
    "robodojo-a5_rig-2_adhoc_b7170662": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_6b249848": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_8e28b4e7": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-6_adhoc_9845443f": ["omen_rig-6", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_27df6ec7": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_814b2413": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_affea30a": ["a5_rig-2", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_08a3e3bd": ["omen-2_rig-4", 1, None, []],
    "robodojo-a5_rig-2_adhoc_87588821": ["a5_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_c65daf9d": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_f63ef973": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen-2_rig-5_adhoc_6c3f0f7c": ["omen-2_rig-5", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_17229b75": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen_rig-6_adhoc_b045d9d8": ["omen_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_9b375fe3": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen_rig-2_adhoc_6b00131b": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_c8ef86dd": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_56459f57": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_8ef05afc": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_9dbc88ba": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-1_adhoc_d95b1a71": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_49f34bc5": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_88f4b19f": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_5add20ae": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_117521f9": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_ea054110": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_680b74e4": ["omen_rig-6", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_193551f0": ["omen_rig-1", 1, None, []],
    "robodojo-a5_rig-6_adhoc_9adc969a": ["a5_rig-6", 1, None, []],
    "robodojo-a5_rig-2_adhoc_5d770f41": ["a5_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_422bec37": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_5dc6fb14": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_290cedba": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_8dd929f4": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_5f54df7d": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_c14a2cec": ["omen_rig-6", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_a86050c4": ["omen_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_50be163b": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_77add1c8": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-1_adhoc_00dcc3c2": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_79fbfa01": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_22d2824c": ["a5_rig-2", 1, None, []],
    "robodojo-a5_rig-6_adhoc_c580a645": ["a5_rig-6", 1, None, []],
    "robodojo-a5_rig-2_adhoc_089dd266": ["a5_rig-2", 1, None, []],
    "robodojo-omen-2_rig-1_adhoc_db5b1b8f": ["omen-2_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_5bbea9ee": ["omen_rig-1", 1, None, []],
    "datacenterbench-omen_rig-2_adhoc_a22120c8": ["omen_rig-2", 1, None, []],
    "rdc-agy-helium-4be24d57": ["rig-19", 1, None, []],
    "rdc-agy-helium-8102ce63": ["rig-8", 1, None, []],
    "rdc-agy-helium-ae50653d": ["rig-19", 1, None, []],
    "rdc-agy-helium-b5972691": ["rig-22", 1, None, []],
    "rdc-agy-helium-1416ad67": ["rig-19", 1, None, []],
    "rdc-agy-helium-95f75987": ["rig-8", 1, None, []],
    "rdc-agy-helium-e66aecd1": ["rig-8", 1, None, []],
    "luna-omen_rig-1_adhoc_642f1cec": ["omen_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_58236e6e": ["omen_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_1b7d74f1": ["omen_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_bfd5fa1f": ["omen_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_f8fc5d65": ["omen_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_389e0692": ["omen_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_0a5b37c4": ["omen_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_85df0732": ["omen_rig-1", 1, None, []],
    "simple-omen-2_rig-4_adhoc_64cde433": ["omen-2_rig-4", 1, None, []],
    "simple-omen-2_rig-4_adhoc_009ada21": ["omen-2_rig-4", 1, None, []],
    "luna-omen_rig-1_adhoc_48e06d8f": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_04f8cbf3": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_bab95408": ["omen_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_b36f6fb0": ["omen-2_rig-2", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_60936b47": ["omen_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_4d345836": ["omen_rig-1", 1, None, []],
    "robodojo-a5_rig-4_adhoc_d3108ea2": ["a5_rig-4", 1, None, []],
    "robodojo-a5_rig-2_adhoc_5b0ecf0b": ["a5_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_556db90c": ["a5_rig-2", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_d16d6c96": ["omen-2_rig-4", 1, None, []],
    "robodojo-a5_rig-2_adhoc_3a276a91": ["a5_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_b2f14ca2": ["a5_rig-2", 1, None, []],
    "robodojo-a5_rig-5_adhoc_e2e9bb9d": ["a5_rig-5", 1, None, []],
    "robodojo-a5_rig-6_adhoc_9ad7df76": ["a5_rig-6", 1, None, []],
    "robodojo-omen-2_rig-4_adhoc_deba1549": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen-2_rig-3_adhoc_dc7b699c": ["omen-2_rig-3", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_1d84f788": ["omen_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_7af42442": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-6_adhoc_644d269c": ["omen_rig-6", 1, None, []],
    "robodojo-a5_rig-2_adhoc_61c47951": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_c0a94a30": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-5_adhoc_80174a1c": ["a5_rig-5", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_78c40f06": ["omen_rig-6", 1, None, []],
    "robodojo-omen-2_rig-4_adhoc_3e8235f2": ["omen-2_rig-4", 1, None, []],
    "simple-omen-2_rig-3_adhoc_1336b605": ["omen-2_rig-3", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_ff2e768f": ["omen-2_rig-4", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_e64600eb": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_d95c7b23": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_25bce81a": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_cfd6d0a9": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-6_adhoc_794d23fa": ["omen_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_8987b031": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_fc3dc406": ["a5_rig-2", 1, None, []],
    "robodojo-omen-2_rig-3_adhoc_29b81aa0": ["omen-2_rig-3", 1, None, []],
    "luna-omen_rig-1_adhoc_6b62b7d3": ["omen_rig-1", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_92705452": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_494b748a": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-6_adhoc_bf2274df": ["a5_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_a280eafa": ["omen_rig-2", 1, None, []],
    "luna-omen_rig-1_adhoc_4597d456": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_8005020b": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-6_adhoc_8d8e1575": ["a5_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_4c12f098": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_5655dad9": ["omen-2_rig-4", 1, None, []],
    "robodojo-a5_rig-6_adhoc_8de40064": ["a5_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_78d57363": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_9d31a573": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-5_adhoc_f86d3766": ["a5_rig-5", 1, None, []],
    "robodojo-omen-2_rig-3_adhoc_a97ee6a3": ["omen-2_rig-3", 1, None, []],
    "luna-omen_rig-1_adhoc_0873575d": ["omen_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_ff547074": ["omen_rig-1", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_b72e75dd": ["omen-2_rig-2", 1, None, []],
    "datacenterbench-omen-2_rig-5_adhoc_8f352e99": ["omen-2_rig-5", 1, None, []],
    "robodojo-omen_rig-2_adhoc_5d73c7aa": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_f509b2db": ["omen_rig-2", 1, None, []],
    "luna-omen_rig-1_adhoc_f86d2faf": ["omen_rig-1", 1, None, []],
    "robodojo-a5_rig-2_adhoc_fa21e587": ["a5_rig-2", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_e1fedbf6": ["omen-2_rig-4", 1, None, []],
    "robodojo-a5_rig-5_adhoc_303e8631": ["a5_rig-5", 1, None, []],
    "luna-omen_rig-1_adhoc_439be9f0": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_c074c198": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_897652d7": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_69abc789": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_76335623": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-6_adhoc_049d9eaa": ["a5_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_ec8c728d": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_3371592f": ["a5_rig-2", 1, None, []],
    "simple-omen-2_rig-4_adhoc_121d2b0b": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen_rig-2_adhoc_0e98e360": ["omen_rig-2", 1, None, []],
    "luna-omen_rig-1_adhoc_0e0620bc": ["omen_rig-1", 1, None, []],
    "robodojo-a5_rig-2_adhoc_09076e28": ["a5_rig-2", 1, None, []],
    "robodojo-a5_rig-6_adhoc_764654bb": ["a5_rig-6", 1, None, []],
    "robodojo-a5_rig-2_adhoc_12573dde": ["a5_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_64174e5a": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_c9286bb1": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_a411d119": ["a5_rig-2", 1, None, []],
    "datacenterbench-omen_rig-2_adhoc_8790d555": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_e91f15e1": ["omen_rig-6", 1, None, []],
    "robodojo-a5_rig-4_adhoc_a38afb85": ["a5_rig-4", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_3469ab19": ["omen_rig-1", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_fc2271ff": ["omen-2_rig-4", 1, None, []],
    "robodojo-a5_rig-2_adhoc_e36453de": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_286dba6e": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_72971aa5": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_343c4dbd": ["omen_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_b882e829": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_3e049f73": ["a5_rig-2", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_657ff004": ["omen-2_rig-4", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_6f04b58b": ["omen_rig-1", 1, None, []],
    "robodojo-a5_rig-6_adhoc_337e8f44": ["a5_rig-6", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_842a10ca": ["omen_rig-6", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_04e6c1eb": ["omen-2_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_0533a42b": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_8a567132": ["omen_rig-2", 1, None, []],
    "simple-omen-2_rig-4_adhoc_0c6181c3": ["omen-2_rig-4", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_23418c9c": ["omen_rig-6", 1, None, []],
    "luna-omen_rig-1_adhoc_84879da8": ["omen_rig-1", 1, None, []],
    "robodojo-a5_rig-6_adhoc_026e0a4f": ["a5_rig-6", 1, None, []],
    "robodojo-a5_rig-6_adhoc_fd45af0c": ["a5_rig-6", 1, None, []],
    "robodojo-omen-2_rig-3_adhoc_3cce0c0c": ["omen-2_rig-3", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_bddc1b48": ["omen_rig-6", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_27f95724": ["omen-2_rig-4", 1, None, []],
    "robodojo-a5_rig-2_adhoc_18f5aefd": ["a5_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_118db4b0": ["a5_rig-2", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_f0a9d89d": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen_rig-2_adhoc_66f86aed": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_7bb4f76c": ["omen_rig-1", 1, None, []],
    "robodojo-a5_rig-2_adhoc_bee7badb": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_1781b940": ["omen_rig-2", 1, None, []],
    "luna-omen_rig-1_adhoc_e3304c8e": ["omen_rig-1", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_7eb2f842": ["omen_rig-1", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_366104ac": ["omen-2_rig-4", 1, None, []],
    "luna-omen_rig-1_adhoc_0403c995": ["omen_rig-1", 1, None, []],
    "simple-omen-2_rig-4_adhoc_524f151e": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen_rig-2_adhoc_ab39fde6": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_e9c38a37": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_0a25f78c": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_b02a334e": ["omen_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_698b8e61": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_76199f48": ["omen_rig-2", 1, None, []],
    "simple-omen-2_rig-4_adhoc_11b6684b": ["omen-2_rig-4", 1, None, []],
    "simple-omen-2_rig-4_adhoc_a8d52979": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen_rig-2_adhoc_51a6a46d": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_3a10d2f0": ["omen_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_705faac3": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_efd45f49": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_194514c8": ["a5_rig-2", 1, None, []],
    "robodojo-omen-2_rig-4_adhoc_cf0026db": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen_rig-2_adhoc_35a907a2": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_35c6e483": ["a5_rig-2", 1, None, []],
    "robodojo-omen-2_rig-3_adhoc_118b151b": ["omen-2_rig-3", 1, None, []],
    "luna-omen_rig-1_adhoc_7e4a9d7b": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_edb4a652": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_1b33be46": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_92fef7b7": ["a5_rig-2", 1, None, []],
    "robodojo-a5_rig-5_adhoc_59956cfc": ["a5_rig-5", 1, None, []],
    "robodojo-a5_rig-2_adhoc_148d6ad9": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_2190daaf": ["omen_rig-2", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_eec153df": ["omen-2_rig-2", 1, None, []],
    "datacenterbench-omen_rig-2_adhoc_e16208cc": ["omen_rig-2", 1, None, []],
    "robodojo-omen-2_rig-1_adhoc_0a854f66": ["omen-2_rig-1", 1, None, []],
    "robodojo-a5_rig-2_adhoc_c1e54582": ["a5_rig-2", 1, None, []],
    "luna-omen_rig-1_adhoc_9c988a21": ["omen_rig-1", 1, None, []],
    "luna-omen_rig-1_adhoc_b38f3075": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_b7f0d5d3": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_36cb93b5": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-6_adhoc_f8b88329": ["a5_rig-6", 1, None, []],
    "robodojo-omen_rig-2_adhoc_e52c12d6": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_172cbc76": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_db1d400c": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_39d07470": ["a5_rig-2", 1, None, []],
    "datacenterbench-omen_rig-2_adhoc_209e6636": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_52f96b27": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen_rig-2_adhoc_620f04a6": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_420ac3cf": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-5_adhoc_0fe48b9b": ["a5_rig-5", 1, None, []],
    "robodojo-a5_rig-5_adhoc_077db8a5": ["a5_rig-5", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_4e938c72": ["omen_rig-6", 1, None, []],
    "datacenterbench-omen_rig-2_adhoc_92df83be": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-5_adhoc_7309626f": ["a5_rig-5", 1, None, []],
    "simple-omen-2_rig-4_adhoc_2e09f267": ["omen-2_rig-4", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_9c3be611": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen_rig-2_adhoc_b9eba08f": ["omen_rig-2", 1, None, []],
    "luna-omen_rig-1_adhoc_b295ac85": ["omen_rig-1", 1, None, []],
    "robodojo-omen-2_rig-3_adhoc_5c02efed": ["omen-2_rig-3", 1, None, []],
    "luna-omen_rig-1_adhoc_018896ac": ["omen_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_5cbc2ffc": ["omen_rig-2", 1, None, []],
    "robodojo-omen-2_rig-1_adhoc_3b92c49d": ["omen-2_rig-1", 1, None, []],
    "robodojo-omen_rig-2_adhoc_6f8d0aca": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_3d51203c": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-6_adhoc_67d4d7d1": ["a5_rig-6", 1, None, []],
    "datacenterbench-omen_rig-1_adhoc_bf689b99": ["omen_rig-1", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_df21bd64": ["omen_rig-6", 1, None, []],
    "luna-omen_rig-1_adhoc_7113545f": ["omen_rig-1", 1, None, []],
    "datacenterbench-omen_rig-6_adhoc_fe59bedd": ["omen_rig-6", 1, None, []],
    "luna-omen_rig-1_adhoc_0a6c880b": ["omen_rig-1", 1, None, []],
    "robodojo-a5_rig-2_adhoc_2dc71d1b": ["a5_rig-2", 1, None, []],
    "robodojo-omen-2_rig-3_adhoc_8deefa55": ["omen-2_rig-3", 1, None, []],
    "datacenterbench-omen_rig-2_adhoc_a1c95304": ["omen_rig-2", 1, None, []],
    "robodojo-a5_rig-2_adhoc_659a3d9e": ["a5_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_f3bceb3e": ["omen_rig-2", 1, None, []],
    "luna-omen_rig-1_adhoc_fadc022f": ["omen_rig-1", 1, None, []],
    "robodojo-omen-2_rig-2_adhoc_76dc7ed1": ["omen-2_rig-2", 1, None, []],
    "simple-omen-2_rig-4_adhoc_49acabdd": ["omen-2_rig-4", 1, None, []],
    "robodojo-a5_rig-2_adhoc_7d55f98c": ["a5_rig-2", 1, None, []],
    "datacenterbench-omen_rig-2_adhoc_357069c1": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_51407840": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_737717c2": ["omen_rig-2", 1, None, []],
    "robodojo-omen_rig-2_adhoc_4330fa4c": ["omen_rig-2", 1, None, []],
    "datacenterbench-omen-2_rig-4_adhoc_d59c49d8": ["omen-2_rig-4", 1, None, []],
    "robodojo-omen_rig-2_adhoc_f8c715b0": ["omen_rig-2", 1, None, []],
    "luna-omen_rig-1_adhoc_6ba5190b": ["omen_rig-1", 1, None, []],
    "robodojo-a5_rig-4_adhoc_d7581d48": ["a5_rig-4", 1, None, []],
    "datacenterbench-omen_rig-2_adhoc_d5cc04c6": ["omen_rig-2", 1, None, []],
}
INDEX_SHA = "13c99d48cc26f4e7a7b3cc7c46df156a30722941484175851169b3f3f8c98623"
RECEIPTS = {}
from html import unescape


def catalog(annotations):
    index = checked(CACHE, "all-runs/" + REV + ".json", INDEX_SHA)
    runs = {a["id"]: a for a in json.loads(index.read_bytes())["runs"]}
    if ANNOTATED and set(annotations) != {v[2] for v in COHORT.values()}:
        raise ValueError("Unmatched annotations")
    for key, (rig, score, uid, proof) in COHORT.items():
        a = runs[key]
        if (
            a["score"] != score
            or (not ANNOTATED and score != 1)
            or (ANNOTATED and not 0 < score < 1)
        ):
            raise ValueError("Score changed: " + key)
        if ANNOTATED and len(proof) != len(
            annotations[uid]["progress_evidence"]["reviewed_events"]
        ):
            raise ValueError(uid)
        yield key, f"{a['benchmark']}/{rig}/{a['task']}", a


def fetch_log(url):
    u = urlparse(url)
    if u.scheme != "https" or u.netloc != "runs.robocurve.org" or u.query:
        raise ValueError(url)
    return checked(
        CACHE, u.path.lstrip("/"), root="https://runs.robocurve.org/"
    ).read_bytes()


def text(value):
    return dict(type="text", text=value)


def call(i, name, args):
    return dict(
        id=f"call_{i}", type="function", function=dict(name=name, arguments=args)
    )


def coding(html, url):
    rec = json.loads(re.search(r'id="rec">(.*?)</script>', html, re.S)[1])
    prompt = re.search(
        r'<summary>prompt</summary><div class="content">(.*?)</div>', html, re.S
    )
    if not prompt:
        raise ValueError("Missing task prompt")
    messages = [dict(role="user", content=[text(unescape(prompt[1]))])]
    targets = []
    images = []
    for i, x in enumerate(rec["steps"]):
        name = x["kind"]
        if name == "say":
            if x["text"]:
                messages.append(dict(role="assistant", content=x["text"]))
            continue
        if name == "look":
            path = frame(fetch_log(urljoin(url, x["image"])))
            images.append(path)
            result = [dict(type="image", image=path)]
        else:
            result = [
                text(
                    str(
                        x.get("output")
                        or x.get("error")
                        or "exit=" + str(x.get("exit_code"))
                    )
                )
            ]
        params = {
            k: v
            for k, v in x.items()
            if k not in ("output", "error", "exit_code", "image", "t", "kind")
        }
        c = call(i, name, json.dumps(params))
        if (
            name == "run" and x.get("exit_code") == 0
            if ANNOTATED
            else x.get("exit_code") in (None, 0)
        ) and not x.get("error"):
            targets.append(len(messages))
        messages.extend(
            [
                dict(role="assistant", content="", tool_calls=[c]),
                dict(role="tool", name=name, tool_call_id=c["id"], content=result),
            ]
        )
    clean = re.sub(r"/(?:home|root)/[\w.-]+/", "/workspace/", json.dumps(messages))
    return json.loads(clean), targets, images


def robot(html):
    # Only read raw transcript blocks. The page repeats agent responses for display.
    sections = re.findall('<details class="raw-transcript">(.*?)</details>', html, re.S)
    observations = defaultdict(list)
    images = []
    for cell in re.findall('<figure class="frame-cell">(.*?)</figure>', html, re.S):
        info = re.search(
            'data-camera="([^"]+)" data-step="([0-9]+)".*?src="data:image/[^;]+;base64,([^"]+)"',
            cell,
            re.S,
        )
        if info:
            camera, step, data = info.groups()
            path = frame(base64.b64decode(data))
            if camera == "top_cam":
                images.append(path)
            observations[int(step)].append(dict(type="image", image=path))
    messages = []
    targets = []
    pending = []
    for i, section in enumerate(sections):
        events = re.split('<div class="message [^"]+">', section)[1:]
        for event in events:
            role = re.search('<div class="role">([^<]+)</div>', event)[1]
            content = re.search('<div class="content">(.*?)</div>', event, re.S)
            value = unescape(content[1]) if content else ""
            if role in ("system", "user"):
                blocks = [text(value)]
                if role == "user" and i:
                    steps = set(
                        map(
                            int,
                            re.findall(r"camera ['\"]?\w+['\"]? \(step (\d+)\)", value),
                        )
                    )
                    for step in sorted(steps):
                        blocks += observations[step]
                messages.append(dict(role=role, content=blocks))
            elif role == "assistant":
                msg = dict(role=role, content=value)
                for raw in re.findall('<div class="call">(.*?)</div>', event, re.S):
                    name, params = unescape(raw).split("(", 1)
                    c = call(
                        len(messages) * 100 + len(pending),
                        name.strip(),
                        params.rstrip().removesuffix(")"),
                    )
                    msg.setdefault("tool_calls", []).append(c)
                    pending.append((c, len(messages)))
                if msg.get("tool_calls") or value.strip():
                    messages.append(msg)
            elif role == "tool":
                c, index = pending.pop(0)
                messages.append(
                    dict(
                        role=role,
                        name=c["function"]["name"],
                        tool_call_id=c["id"],
                        content=[text(value)],
                    )
                )
                if (
                    value.startswith("executing move_to over ")
                    if ANNOTATED
                    else not re.match(r"(error|rejected|failed|blocked)", value, re.I)
                ):
                    targets.append(index)
    return messages, sorted(set(targets)), images


def convert_selected(selected, annotations):
    for key, (layout, a) in selected.items():
        rig, score, uid, proof = COHORT[key]
        html = fetch_log(a["log"]).decode()
        if "</html>" not in html:
            raise ValueError("Incomplete log: " + key)
        msgs, targets, images = (
            coding(html, a["log"]) if 'id="rec">' in html else robot(html)
        )
        if not images or not targets:
            raise ValueError("Missing visual interactions: " + key)
        visible = {
            b["image"]
            for m in msgs
            if isinstance(m["content"], list)
            for b in m["content"]
            if b["type"] == "image"
        }
        if not set(images) <= visible:
            raise ValueError("Observation step mismatch: " + key)
        label = (
            annotations[uid]
            if ANNOTATED
            else dict(episode_id=key, success=True, outcome_tier="success_complete")
        )
        evidence = {}
        if ANNOTATED:
            for event, (i, sha) in zip(
                label["progress_evidence"]["reviewed_events"], proof
            ):
                if not Path(images[i]).stem.startswith(sha):
                    raise ValueError("Reviewed frame changed: " + key + " " + event)
                evidence[event] = images[i]
        receipts = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
        receipt_refs = {}
        if ANNOTATED:
            events = label["progress_evidence"].get("execution_receipts", [])
            for event, i in zip(events, RECEIPTS.get(uid, []), strict=True):
                m = msgs[receipts[i]]
                if not any(
                    c["id"] == m["tool_call_id"]
                    for t in targets
                    for c in msgs[t].get("tool_calls", [])
                ):
                    raise ValueError("Unverified execution receipt " + event)
                receipt_refs[event] = receipts[i]
        meta = dict(
            label,
            receipt_message_indices=receipt_refs,
            source_episode_ref=key,
            split="eval",
            layout_id=layout,
            suite_or_task=a["task"],
            rig=rig,
            benchmark=a["benchmark"],
            control=a.get("control"),
            source_score=score,
            termination_reason=a.get("termination"),
            success_evidence=f"Official score {score}",
            model=a.get("model"),
            reviewed_frames=evidence,
        )
        yield key, [dict(uid=uid or key, messages=msgs, supervise=targets, meta=meta)]


if __name__ == "__main__":
    main()
