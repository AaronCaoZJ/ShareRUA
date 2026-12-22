"""Robocurve real robot partial progress | Local ShareRUA conversion | MIT
Robocurve (Robocurve, Inc.) provided the original observations, trials and grades. ShareRUA Maintainers (StarVLA Community) selected trials, annotated progress, implemented the converter and validated the export.
Use the official Robocurve run index and trial logs. Keep the original cohort by native ID. Image fingerprints link reviewed frames to their annotation IDs.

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
    "simple-omen-2_rig-3_adhoc_536b0b62",
    "robodojo-omen-2_rig-3_adhoc_861904ad",
    "robodojo-omen-2_rig-1_adhoc_d33baf67",
]
CAP = 20
EXPECTED_COUNT = 444
ANNOTATED = True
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
        "source_attribution": "Robocurve (Robocurve, Inc.) provided the original observations, trials and grades. ShareRUA Maintainers (StarVLA Community) selected trials, annotated progress, implemented the converter and validated the export.",
        "source_dataset_name": "https://robocurve.org/all-runs/",
        "source_revision": "runs.13c99d48cc26",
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
        "upstream_source_url": "https://robocurve.org/all-runs/runs.13c99d48cc26.json",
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
ANNOTATIONS_SHA256 = "f480f980e94b5199dfb8242e8093e04f7c4539dc3a84ff5abeddbb7c28852a7d"
COHORT = {
    "rdc-claude-code-0704f05e": [
        "rig-3",
        0.9,
        "oar_robocurve_c60459f4b90dbfea3680",
        [
            [0, "8208fd92856bf2fc5f15"],
            [20, "dc2b669e992cab3eafc1"],
            [40, "4aadd928bb5094954a87"],
            [60, "27c6a316c4b95b457532"],
        ],
    ],
    "rdc-claude-code-2cf0ca0e": [
        "rig-5",
        0.9,
        "oar_robocurve_7aa2840f502a317160b5",
        [
            [0, "98ef6c5462b57c4c0ca9"],
            [21, "1f4fb4a5ca8543cbe587"],
            [42, "155cd141937675188ce6"],
            [63, "7f6f3bfebea3ff023085"],
        ],
    ],
    "rdc-claude-code-3a8ee241": [
        "rig-5",
        0.83,
        "oar_robocurve_0f3b276fa723b07c9724",
        [
            [0, "dec642941ec9f9b8232f"],
            [14, "6414b52eee98533d3f57"],
            [29, "d593f12e2daa47c02465"],
            [43, "b701168ca4acb09465ff"],
        ],
    ],
    "rdc-claude-code-3f1ab9f9": [
        "rig-1",
        0.75,
        "oar_robocurve_bcebfecd9903cd1ba9fd",
        [
            [0, "d59fe417cb2573ed9d34"],
            [28, "e22093e05c3f97c1babc"],
            [56, "6d66c8afcea9d3af66ca"],
            [84, "58651386bfd9ece33490"],
        ],
    ],
    "rdc-claude-code-4b7aa84e": [
        "rig-1",
        0.75,
        "oar_robocurve_f99aa2ec38c8ae8e26ef",
        [
            [0, "d5dd7b7fe4b9197f42de"],
            [41, "eec90c9fde9f63afbccb"],
            [83, "3e4f038e6404037e7710"],
            [124, "b6872ef9b067270ad3b5"],
        ],
    ],
    "rdc-claude-code-4be62f85": [
        "rig-3",
        0.83,
        "oar_robocurve_51b69612fbc9d0a2dfbb",
        [
            [0, "51520ddb4dd74391ee54"],
            [10, "e7225ec5c565fcab3c8b"],
            [20, "fad23aca93d82268902e"],
            [29, "7db07e62bb6a8d5808f5"],
        ],
    ],
    "rdc-claude-code-5658cb9c": [
        "rig-3",
        0.83,
        "oar_robocurve_45a4bd65c707dea950c0",
        [
            [0, "10074bd70bf994a81196"],
            [19, "d62fe25192af47dac498"],
            [38, "ba38cd068edb70db2bf1"],
            [57, "bcb9d6d53bfbdaf73614"],
        ],
    ],
    "rdc-claude-code-70a6f37c": [
        "rig-1",
        0.75,
        "oar_robocurve_14ab913d92f0cc40d967",
        [
            [0, "bf3d48418ada6fc7e2ae"],
            [46, "e60ca1edaee7347b1b6e"],
            [92, "faacdccb55d46bf4b029"],
            [137, "debceed44f58b0d25112"],
        ],
    ],
    "rdc-claude-code-81134ad6": [
        "rig-1",
        0.75,
        "oar_robocurve_176084a8faacc3a15fec",
        [
            [0, "962bb0e5a0aa2c86f480"],
            [24, "ea5942bfda902294c3b9"],
            [49, "be615404b47a2f67fe4a"],
            [73, "fd3ead5134513729151a"],
        ],
    ],
    "rdc-claude-code-877ec85d": [
        "rig-3",
        0.67,
        "oar_robocurve_a75689cc738ea3fba24c",
        [
            [0, "3d0388d82f48e8de3be7"],
            [18, "4b35008bb687f3d145c8"],
            [37, "0d7df72ea188e2dce299"],
            [55, "4a16acb00ea917f9e2af"],
        ],
    ],
    "rdc-claude-code-97874b05": [
        "rig-5",
        0.1,
        "oar_robocurve_9b88ac74cd91580808f4",
        [
            [0, "fc4e2a88f0b522ad8b4e"],
            [18, "f8ffdf5edffc99634bc7"],
            [36, "7cd2637e9d86e2be07e8"],
            [54, "bf0a5fe77348751b09f0"],
        ],
    ],
    "rdc-claude-code-b7ee6dd9": [
        "rig-5",
        0.3,
        "oar_robocurve_61729b4444c77019b197",
        [
            [0, "b0e8326b7161cac0d0d1"],
            [23, "ca9a6e283b08960c1e8e"],
            [46, "237634a2ac0efd7a71c3"],
            [68, "0741ded3aa7d21f1d811"],
        ],
    ],
    "rdc-claude-code-d301a713": [
        "rig-5",
        0.3,
        "oar_robocurve_28b6ef51ca37e46f639a",
        [
            [0, "33d0282a0dde4e69ff9d"],
            [18, "580ee2bfbfd5876f58cd"],
            [37, "8c4c4dafb7e71578695c"],
            [55, "375ba6c23b41a7b288dd"],
        ],
    ],
    "rdc-claude-code-fdddba70": [
        "rig-2",
        0.7,
        "oar_robocurve_7f59a9dddd00921e48bc",
        [
            [0, "ec9bb570e93ba9c4c9c1"],
            [21, "8a53fc1b3f583e3e2b32"],
            [43, "f5e3f4effc85b16a54dc"],
            [64, "c196e2efb4d2ef443af0"],
        ],
    ],
    "rdc-codex-30cbe42e": [
        "rig-3",
        0.75,
        "oar_robocurve_79780151b1f92e09e9bf",
        [
            [0, "0124376d2cabbd155ba2"],
            [76, "8784ff3596c52ad07685"],
            [152, "be64cf40554ee9ef090e"],
            [228, "1767b6428313bc2e577d"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_0ba9c6e0": [
        "omen-2_rig-1",
        0.2,
        "oar_robocurve_93d617f668217fc0e66f",
        [
            [0, "b293c66595dd77ff06cb"],
            [9, "6075bde1a167072c88cc"],
            [18, "1b0d7adee80f3ee14224"],
            [26, "b2fbfd275a26b92dad8f"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_f6b57be5": [
        "omen-2_rig-1",
        0.1,
        "oar_robocurve_374d46074879078798df",
        [[0, "8f7a71740136655f79b8"], [19, "6eaea172188cf00e90ba"]],
    ],
    "robodojo-omen-2_rig-2_adhoc_d9f4d932": [
        "omen-2_rig-2",
        0.75,
        "oar_robocurve_83b831352114007bfe44",
        [
            [0, "db6edb759812aaea281f"],
            [12, "3ddaf26f2a6ae8b191ae"],
            [24, "94ca1ba30b339b500e66"],
            [35, "7349cdfe5cf6a2e267c9"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_87c313a7": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_f839c21b4971a6fef64c",
        [
            [0, "206e5716701030bf67e2"],
            [4, "e96cf49c5a36dc7f0c95"],
            [8, "104c913c0d3c21b45c90"],
            [12, "c089b455d8aef826d254"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_f5c50667": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_14e6deceb1dbe7e57a54",
        [
            [0, "c0ba3ce509bb65b83e67"],
            [9, "57c9e1f7db95324fccc9"],
            [19, "036a9a9290b473dc3616"],
            [28, "0e923f60b3ba36b9c47f"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_3519b20f": [
        "omen-2_rig-5",
        0.1,
        "oar_robocurve_ae847dd527ccca03841e",
        [
            [0, "b93454445bcfd52f9cef"],
            [6, "e5f9556b7a217c211532"],
            [12, "c5b604edb4414b79ede5"],
            [18, "82b8adb625fa66cb6154"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_5084688e": [
        "omen-2_rig-5",
        0.1,
        "oar_robocurve_ce30aa99194e97c2f790",
        [
            [0, "1197768ea924e40e86cc"],
            [4, "ecd76ca88ba65adaa430"],
            [9, "7fdc5f089cb355d066fb"],
            [13, "636e86c71090de6dbf84"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_bec49898": [
        "omen-2_rig-5",
        0.25,
        "oar_robocurve_c808650251f5fc92da31",
        [
            [0, "293b8646b1ab197d23b6"],
            [5, "3b7a2549046bb026d4ad"],
            [10, "699a1c10f17cd5141d35"],
            [15, "8bce2be0f88ff7d32aa9"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_4d167dcd": [
        "omen_rig-1",
        0.2,
        "oar_robocurve_c483cdb7970444f9fe54",
        [
            [0, "c7e4d2cbc882cbfcba4b"],
            [10, "54e982c7acca42fcf439"],
            [20, "01c16fc8b5d69025331a"],
            [29, "10336c5bd45ed91b867d"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_ab6d74fe": [
        "omen_rig-2",
        0.1,
        "oar_robocurve_44882fbaf4cb66e00d9f",
        [
            [0, "783030c841d24e6f7f1d"],
            [7, "e3cfa46baa3facf161d5"],
            [15, "e1dacbb853faaf711067"],
            [22, "a78efb71d5b3d7788c72"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_abf3adc4": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_3572909065b7d2436ae9",
        [
            [0, "6c612375e8147404545d"],
            [5, "e60828731416006706d9"],
            [11, "1d71a591f2134758eb68"],
            [16, "28e5af3a7bac408a92ce"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_6a616c31": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_078aa69aa33357408c91",
        [
            [0, "0b12ee89c969a784b6d3"],
            [20, "723487ed9c51ccf3a460"],
            [39, "6250603f1f84b58f1491"],
        ],
    ],
    "datacenterbench-omen_rig-1_adhoc_db8d86b5": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_f63cdd3960ea518df7d1",
        [
            [0, "70ded8366d8cbdaa5b3f"],
            [20, "cacc0beaaf7ece514ce2"],
            [39, "78910bbfe20a53a2fe76"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_9b15503d": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_b05ee57047858ad19982",
        [
            [0, "5985d29c635ab66fa7a4"],
            [13, "d9688213ddf4d2234b7e"],
            [26, "5c2ba4649abd5f0d7b7c"],
            [39, "81faaf872b8885fbbea6"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_9a5f2550": [
        "a5_rig-1",
        0.5,
        "oar_robocurve_06e274dcbe49f94f8e66",
        [
            [0, "706fd7b8e539730dd447"],
            [20, "de22773e4c8301cb1eb2"],
            [39, "c027e533992061d2ce7f"],
        ],
    ],
    "robodojo-omen-2_rig-2_adhoc_979b9201": [
        "omen-2_rig-2",
        0.25,
        "oar_robocurve_71201b0cd15b51f20f15",
        [
            [0, "ebee57281ed68d8842e2"],
            [13, "6ec5a7fc9aadfb98eb32"],
            [27, "e0ec5f0506b1db93783a"],
            [40, "58297c07451d9f513d1e"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_8971bca5": [
        "omen-2_rig-5",
        0.25,
        "oar_robocurve_cf781a91cc96dfc4692a",
        [
            [0, "37a3204ed9880b04654f"],
            [12, "7d314cfeb1c25ee5e899"],
            [25, "d452722a5d0fdb77db31"],
            [37, "5d2d1ec62fb0e0111a5d"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_58947f52": [
        "a5_rig-1",
        0.5,
        "oar_robocurve_5c32dc291162cd38f9f1",
        [
            [0, "1d358da80041d91ef625"],
            [18, "668a45d8ca64a2c22f81"],
            [35, "63c260840846a0c6cd58"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_da3709d6": [
        "omen-2_rig-5",
        0.25,
        "oar_robocurve_eb123f14d7890c4a1d4a",
        [
            [0, "5046018035e552873195"],
            [13, "56fc5b1f376de5e2f10b"],
            [26, "7030d2a73236b159c3f7"],
            [39, "15d13b323798f2140218"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_a461085f": [
        "omen_rig-1",
        0.7,
        "oar_robocurve_8f41bb2bca5cc12c30d2",
        [
            [0, "1bd0fc144d10cbea9182"],
            [20, "6b6da26bf7dced20f8d3"],
            [39, "7650739b1b757436200d"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_8eecfada": [
        "a5_rig-5",
        0.7,
        "oar_robocurve_4ada050b9c55860e9516",
        [
            [0, "b324033602d7bb85b996"],
            [12, "56125a01c6418e709afe"],
            [24, "7fd20dd30f3da9bb2e15"],
            [36, "2579551f2ece4f1b166b"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_85912be8": [
        "omen_rig-1",
        0.4,
        "oar_robocurve_37a20bdd5de53c2a25b7",
        [
            [0, "763cfbcc7f84cf004d3a"],
            [10, "aea07864929441e33aea"],
            [21, "b9752c831252e9d90bb4"],
            [31, "7495f694c092b63a540f"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_01f52d9b": [
        "omen-2_rig-5",
        0.5,
        "oar_robocurve_2e4c4870bd696f2d18be",
        [
            [0, "1ac2e0419bdf960f9c08"],
            [11, "85e72087d44f9ccd7be8"],
            [22, "c347f5ce863f3b33d7fa"],
            [33, "b93428dcd67985272deb"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_8308df6c": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_3e549f5dd89d96670b2a",
        [[0, "a3a434579359b831d61d"], [40, "8e7896ef23918939c363"]],
    ],
    "robodojo-a5_rig-6_adhoc_fbfdf6c7": [
        "a5_rig-6",
        0.83,
        "oar_robocurve_5d2689f592cb8610718e",
        [
            [0, "b6e1f60b9b50b91c23fc"],
            [20, "8b5140f284151e65d30d"],
            [39, "fd55fdde80492768fed7"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_69715f2f": [
        "omen-2_rig-5",
        0.5,
        "oar_robocurve_a67487afc290a5b6ad61",
        [
            [0, "559caa3bc223042bc68f"],
            [11, "41d688bb324fec4876b3"],
            [22, "5d9e816905bafb3df4d8"],
            [33, "b2657de3dc5a91d06a00"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_fa5782d5": [
        "a5_rig-5",
        0.5,
        "oar_robocurve_581cf8eecef1ac775b37",
        [
            [0, "d3afd68ea263fc7f5fe4"],
            [13, "265c527e0ca53196cd89"],
            [26, "ce3388556e6d42d57ade"],
            [39, "0ef2b3e66044122a755d"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_2c849717": [
        "a5_rig-5",
        0.75,
        "oar_robocurve_e4b1da3edcb4e5c12d12",
        [
            [0, "3db51b41dcdf39ca511b"],
            [12, "86849cdc7c6c16d27981"],
            [25, "0be46ed783865d42b192"],
            [37, "84a33e98e853110df9c5"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_f706a862": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_2a620219cb6e23e07127",
        [[0, "1df829fae82e8fe5a469"], [33, "50342e494e91c9db6e8c"]],
    ],
    "robodojo-a5_rig-6_adhoc_cee3b5fe": [
        "a5_rig-6",
        0.83,
        "oar_robocurve_356ffc98b64998e7ff7f",
        [
            [0, "848a4bc88f9d5898bb82"],
            [15, "f0827d906748cd42e3ca"],
            [29, "57d87d819f2210fe2eca"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_a7e143a6": [
        "a5_rig-5",
        0.75,
        "oar_robocurve_9b7f666b39e25520d630",
        [
            [0, "1e86707ae763f33cbfb0"],
            [13, "fe5b05c7dcb0b34ded57"],
            [27, "2f8b2fd5a4b83a60e666"],
            [40, "eeaad9389d1dc316fd12"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_c49b6f25": [
        "omen_rig-1",
        0.3,
        "oar_robocurve_23eea7d9646449274407",
        [[0, "1e7d76c72d663a6abfda"], [38, "49963fd9c0c01a2ea6c9"]],
    ],
    "robodojo-omen-2_rig-1_adhoc_46dec165": [
        "omen-2_rig-1",
        0.9,
        "oar_robocurve_0708befbb418177d8582",
        [[0, "af6627f1c572c9baa5a9"], [39, "496cc3fac19a6ddf53ec"]],
    ],
    "robodojo-omen_rig-2_adhoc_a1618503": [
        "omen_rig-2",
        0.1,
        "oar_robocurve_49a8c0ca08f20eb45ec0",
        [
            [0, "4db1a28bb4a0e0a8d27e"],
            [10, "f5b1e54d1932ac7267cf"],
            [20, "574ee39036bc19d2dcc4"],
            [29, "4ffe99d3bb7360d4fb4a"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_a9482447": [
        "omen_rig-6",
        0.5,
        "oar_robocurve_f1bee9352d945753aab6",
        [[0, "3c545d4fd52dffc2a71e"], [35, "327ddf9a606e94aa9b16"]],
    ],
    "robodojo-omen_rig-6_adhoc_cfbd22e9": [
        "omen_rig-6",
        0.5,
        "oar_robocurve_5bf9f4ef8561e08d4c57",
        [[0, "c536aa3156448049ea1f"], [39, "eef1d66d563a93a706b1"]],
    ],
    "robodojo-omen-2_rig-5_adhoc_65138b75": [
        "omen-2_rig-5",
        0.5,
        "oar_robocurve_0128d94dbae24ec79232",
        [
            [0, "1b5abcb78eb69f8b97eb"],
            [13, "2ec0847802eee0bcd396"],
            [26, "553b0f7c7d7344130319"],
            [38, "3583ba911c6ad09e92e3"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_22990689": [
        "omen-2_rig-5",
        0.5,
        "oar_robocurve_ebaeb5bff31225135d9a",
        [
            [0, "e9ec12a10c9dbc49d550"],
            [12, "c417d3d9de764b2067ac"],
            [25, "021f66a31f69ca8f783d"],
            [37, "0a0b63b93839d7a216b8"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_ec9799a3": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_d931ca3d10ba8d8e787b",
        [
            [0, "b1a28aaf76cba76225c7"],
            [13, "8e3bee9b0de67de33957"],
            [26, "ef76fec5d011dd50ece3"],
            [39, "7817f8c58cb666bcc449"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_d1de7366": [
        "omen-2_rig-1",
        0.3,
        "oar_robocurve_f6a1afc19a6595cf85ba",
        [[0, "d329db435cd1cf3f373e"], [39, "a09cbfb11b15caaef345"]],
    ],
    "robodojo-omen-2_rig-4_adhoc_8359187b": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_15e71a4538bb55fba717",
        [
            [0, "290de9286f8ee1f7c277"],
            [11, "720c8894534a44fdee9e"],
            [22, "95fa7da7a2fc8a26fa7c"],
            [33, "546cc89b3b12e659eebc"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_e5d53500": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_53f2d20a951063549a21",
        [[0, "22cde2a99ac10ee0c3e2"], [40, "78b8012ce2f48049114e"]],
    ],
    "robodojo-omen_rig-1_adhoc_c5d5cadf": [
        "omen_rig-1",
        0.1,
        "oar_robocurve_c4d9f03ed8ac229375da",
        [
            [0, "d7b67dc5a1ca37584b2b"],
            [10, "23b68dc2170072aee2ec"],
            [20, "b6f36c4f04b8fdc6149f"],
            [30, "e91910ccf1810d563b89"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_dfcb0038": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_26cab938e661621fbf52",
        [
            [0, "b0b6766807ba8e3a4d18"],
            [9, "be3a358cd383d63bce8a"],
            [18, "1854018603701cf287ad"],
            [27, "906967d2be5c56ea19c8"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_8b774bf8": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_f2b31a203ecf13829537",
        [
            [0, "d52451950e70d24131a8"],
            [19, "bcb0a93f147a41ebf983"],
            [38, "1e2b543073d3e9662790"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_204ed4be": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_dd53ee185aaadf259b34",
        [
            [0, "08234646c276ee5eaacf"],
            [12, "87f726285c42ab6275a9"],
            [24, "84bf3367de0ee1820878"],
            [36, "128e359837ab25fa0586"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_af73c5af": [
        "omen_rig-1",
        0.3,
        "oar_robocurve_712d750f20a277aba79f",
        [[0, "9087e5f5f4848709ae58"], [35, "dd3576a8a88c0a7fe83f"]],
    ],
    "robodojo-a5_rig-1_adhoc_2c88a182": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_01e386d0449a7c821f91",
        [
            [0, "2f12269ce8d8c9270bb5"],
            [20, "08a64774eee1a05c7ff7"],
            [39, "f81c9b5979f46f021496"],
        ],
    ],
    "datacenterbench-omen_rig-1_adhoc_066c4ea5": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_95b1e4bf0e14089b3805",
        [
            [0, "b449a0032b88468c4894"],
            [20, "0074b98b06f49d70fd61"],
            [39, "b564a344dd512b7bb640"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_426e3569": [
        "omen-2_rig-5",
        0.2,
        "oar_robocurve_df3af551e7bfdd8f35d7",
        [
            [0, "4ff2568a72ca8272925b"],
            [11, "952f7bd064fd01e3a543"],
            [23, "f4607b8ebb0bb0f7b2e9"],
            [34, "f2439367c66edf1ed3a8"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_2864007a": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_7486f4b54ce1aafef64b",
        [[0, "1cc96d99de1fe785e10d"], [37, "c5ceac97916cecfc646d"]],
    ],
    "simple-omen-2_rig-3_adhoc_f6d893b5": [
        "omen-2_rig-3",
        0.5,
        "oar_robocurve_d0bb6a4c186fd2d7d93d",
        [[0, "6f8715068ead1e81a167"], [40, "ab95fa17b61b90f51a62"]],
    ],
    "robodojo-omen_rig-1_adhoc_71760a27": [
        "omen_rig-1",
        0.1,
        "oar_robocurve_15ceaa845b5dfca251e6",
        [
            [0, "bd793bd5841a10256dda"],
            [12, "8644b8425058a426c73c"],
            [24, "7dfc70cf637214c523e4"],
            [36, "6b47400944a5846a2d67"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_82335306": [
        "a5_rig-6",
        0.85,
        "oar_robocurve_ab6ebee567ec8b295cbc",
        [
            [0, "77ebbb6e21d080b34b7e"],
            [13, "bf1f5847fd73dd4692c3"],
            [26, "598399791cf568a1ae33"],
            [39, "70a1d8c6af5408debc59"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_fc1d7043": [
        "a5_rig-4",
        0.66,
        "oar_robocurve_92f8fd60d98f98891606",
        [
            [0, "5f1b30382173528cf386"],
            [20, "afd15f0591fae6458671"],
            [39, "7c34e18b0975591b0fe2"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_c060cf8d": [
        "omen-2_rig-5",
        0.5,
        "oar_robocurve_dc954c1b1f45d57ac9ff",
        [
            [0, "f4027785bb8a374e849f"],
            [13, "8bb54d84f8db5cfb792c"],
            [26, "288ff8a328208313cce6"],
            [38, "42b5635f711cffe5823c"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_484556ed": [
        "omen-2_rig-4",
        0.75,
        "oar_robocurve_9631156d8d0886e02fff",
        [
            [0, "66c1133d9720da1a21fd"],
            [13, "21cb9f144d1e889893f6"],
            [26, "e27061028f7c4c66d914"],
            [39, "0cf7f8d37922f9c60451"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_4990fbb2": [
        "a5_rig-6",
        0.85,
        "oar_robocurve_f5ad0d409c2b535f6ffb",
        [
            [0, "e91e8b57425ed876eec4"],
            [13, "6acd746ab1351232b615"],
            [27, "aeca224760351dca34f7"],
            [40, "cf981e0c10e6c8c4b268"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_8059d55a": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_a025f38cb31a4b524869",
        [
            [0, "0c41731cfc71a0849b35"],
            [12, "15a297797ca99a97e51d"],
            [25, "f7027da34bebd03d80b5"],
            [37, "808e321c18c10bc4d37d"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_fe8405eb": [
        "a5_rig-2",
        0.25,
        "oar_robocurve_01572cef661f9272afc1",
        [
            [0, "33f7e056593d7d7ea7b4"],
            [13, "8c672ce297aed21a87e4"],
            [26, "c45b276f798635bed87b"],
            [38, "1b7d03e38659bbce45a3"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_f12ac0df": [
        "a5_rig-5",
        0.5,
        "oar_robocurve_8ad6789c7a8bf30a81d1",
        [
            [0, "5eeee3191d202d20f49a"],
            [13, "924f22f589fd9218c184"],
            [26, "2f98124007106d6c1d23"],
            [39, "2a31bc9ae307977d441f"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_76080a15": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_5cc2cef9864c23c76e4d",
        [[0, "14b11042c7dc69b05952"], [39, "8c31f0e2ecd90ed533da"]],
    ],
    "robodojo-a5_rig-5_adhoc_f0dcaa9a": [
        "a5_rig-5",
        0.1,
        "oar_robocurve_dd9eb1e18ec3979ff2f7",
        [
            [0, "5a43e2a3b201d7cceb49"],
            [13, "39bf0fb859ce2effb5f5"],
            [26, "6f6176ec5b70f5af2c5e"],
            [38, "8d5c0793e0900630d7e4"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_45080c1a": [
        "omen-2_rig-5",
        0.25,
        "oar_robocurve_20c813a90b36d4501c3d",
        [
            [0, "ce068027a53cbe10d654"],
            [13, "988ab08dac30f57371bf"],
            [26, "2b443fae7d437bb7abfc"],
            [39, "8e02c189f990fd97e0d0"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_c5ce9bf8": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_9fbffbb51144bb49cb17",
        [[0, "82ff23c37be22217f9ab"], [39, "1d264054d1e6a13fefd7"]],
    ],
    "robodojo-omen_rig-1_adhoc_ab6577ee": [
        "omen_rig-1",
        0.1,
        "oar_robocurve_56a18fc96658379460a2",
        [
            [0, "15dcb9302e596360460b"],
            [13, "b9a7df4a206ec6dae0da"],
            [26, "d2b231961dea4cba73aa"],
            [39, "bbba16d0fd183d3f136e"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_b5c872bb": [
        "omen_rig-2",
        0.1,
        "oar_robocurve_67d9577596f8167b03de",
        [
            [0, "8f83607c2c04584773db"],
            [11, "da9f633e3e2629b48b2b"],
            [22, "5b037784a9e7f58dec2a"],
            [33, "4a23178455fd3881c951"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_8b222ec3": [
        "omen-2_rig-1",
        0.5,
        "oar_robocurve_7e98d9479b47ad0c1372",
        [[0, "3683aae13be40a2e30b7"], [40, "eef2034d40a471fe81d5"]],
    ],
    "robodojo-omen-2_rig-5_adhoc_232d5b76": [
        "omen-2_rig-5",
        0.75,
        "oar_robocurve_c98dd38bf0686b8edc63",
        [
            [0, "b47145eb3de635a85e58"],
            [13, "5273a6ddabf6523087ae"],
            [26, "f63202e2c53acae1eee2"],
            [39, "ef2a512554f2459e4182"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_fa9a90e6": [
        "a5_rig-2",
        0.5,
        "oar_robocurve_4fdb44dfdb665ec6cdb0",
        [
            [0, "4c7a1884affcb6203690"],
            [12, "de03cda6cb13300b55da"],
            [25, "3550b1289c3c18b63e1c"],
            [37, "c5a9813e0867e36024eb"],
        ],
    ],
    "simple-omen-2_rig-3_adhoc_536b0b62": [
        "omen-2_rig-3",
        0.5,
        "oar_robocurve_50cb7d39b93fc22c9cf0",
        [[0, "e619aaaab85c82a7bc95"], [12, "ce86ba9f833da32f3d72"]],
    ],
    "robodojo-a5_rig-4_adhoc_a913e1fa": [
        "a5_rig-4",
        0.83,
        "oar_robocurve_053748a2340087f61b58",
        [
            [0, "9377a4ee11abe9f198bb"],
            [20, "a2b1590ac270d402222c"],
            [40, "a52862e4483280cfc89e"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_977b5382": [
        "omen_rig-6",
        0.67,
        "oar_robocurve_948cc4e5b22eff67b299",
        [[0, "7f47f2e9abe21f943fe5"], [38, "d93eedddc74c73dd7bb4"]],
    ],
    "robodojo-omen-2_rig-3_adhoc_861904ad": [
        "omen-2_rig-3",
        0.5,
        "oar_robocurve_92f050730fddafa80fef",
        [[0, "4940481ca4c83b429be7"], [34, "74f6892eba53d8d3bf06"]],
    ],
    "robodojo-omen-2_rig-1_adhoc_d33baf67": [
        "omen-2_rig-1",
        0.3,
        "oar_robocurve_327a5624676cbed54552",
        [[0, "385af74d81f21b691911"], [37, "f014c93b0caba301f6d2"]],
    ],
    "robodojo-a5_rig-6_adhoc_6f013c29": [
        "a5_rig-6",
        0.66,
        "oar_robocurve_e97163de0597eabc8282",
        [
            [0, "6782a0a435b4f8c8c9b8"],
            [17, "79ca4e5d56e53fe98237"],
            [33, "7a3421b1c09341e3e9cb"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_c763f7a7": [
        "omen_rig-1",
        0.2,
        "oar_robocurve_589ae077affa762a9e3c",
        [
            [0, "ec91bae34b16b8d0853c"],
            [13, "be3ff0159fe71a7b1f5f"],
            [27, "c80bf8bd7a95d472ce62"],
            [40, "905e70050a81a4b6364a"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_88caf85e": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_4c57922340c13be2c3a5",
        [
            [0, "6917f250b7c43f502082"],
            [12, "babfca7bb7218df12ad9"],
            [24, "7e589a5be903def60ca8"],
            [36, "40a978857478e10594f6"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_df06a2c1": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_66b36ab1de2fa1f1a503",
        [
            [0, "6dbfe3a50959b750c2c7"],
            [20, "a486988082fc9155256f"],
            [39, "2f01c39eb586067a5f86"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_ef995d6e": [
        "omen-2_rig-5",
        0.25,
        "oar_robocurve_4e91644471a8764e469a",
        [
            [0, "864eb5f64256cdca6548"],
            [13, "73ef3ad87266c2b47ffc"],
            [26, "c28a4de5458db602c7ef"],
            [39, "0a2d6daaed381ad03de6"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_0aa16df0": [
        "omen-2_rig-5",
        0.1,
        "oar_robocurve_79db36f6682dc5059934",
        [
            [0, "39027809a3d95bdc92f6"],
            [6, "618b54801e0089c52183"],
            [13, "976d727e73c09cb6c1ef"],
            [19, "03dd81a8d2e5bb93277f"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_e0d7547e": [
        "a5_rig-5",
        0.75,
        "oar_robocurve_22c2daedd12d534ea44c",
        [
            [0, "779c86db382d7093f49d"],
            [18, "1d2598d670907954c1ad"],
            [36, "6d534f79febeeb979636"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_67c3a0f9": [
        "omen-2_rig-3",
        0.2,
        "oar_robocurve_694b27a7fc0bda885bef",
        [
            [0, "a7efbe5ec46aa4e1dbbd"],
            [13, "458bed47bed90d4f3b0f"],
            [26, "f73c07f0e685bb78061a"],
            [39, "917be783060a4426fdd8"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_1f7f9794": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_5240eb7b2edc99145f08",
        [[0, "0bac67512b509f7fb27e"], [40, "fc97c08e6a99dd83ca0b"]],
    ],
    "robodojo-a5_rig-6_adhoc_ac4976ca": [
        "a5_rig-6",
        0.55,
        "oar_robocurve_a421465066563c5e3717",
        [
            [0, "eb123ddcd73d2896c9a1"],
            [13, "decdc24a8495a01e8a43"],
            [26, "db1dc2afd7ea110b2e63"],
            [38, "938aea66b7c1751b59f6"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_4e605a39": [
        "a5_rig-5",
        0.75,
        "oar_robocurve_4c6639b3dd8a54ada30f",
        [
            [0, "e587f0c8d762195ca42e"],
            [20, "1ecb7cfb552acdcdf0ff"],
            [39, "2c4cabb65678ef180c92"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_e463cd33": [
        "a5_rig-6",
        0.83,
        "oar_robocurve_fb390bec20904a75a96c",
        [
            [0, "c0d73f98509582f56ebd"],
            [17, "d9787b2f9b46041db627"],
            [33, "f15b3a26414a58337f11"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_3c8e8585": [
        "omen_rig-6",
        0.83,
        "oar_robocurve_5d70e3ef9619624d77de",
        [[0, "c0e61f08ab34cc56d978"], [39, "ee0d9c8935c005362780"]],
    ],
    "robodojo-omen-2_rig-4_adhoc_235427a0": [
        "omen-2_rig-4",
        0.75,
        "oar_robocurve_62710d8a6ba7fae9e6c8",
        [
            [0, "744e4f199d37ba9adccd"],
            [13, "4340444744855608ff8a"],
            [26, "b18962cba8a291bf4b7b"],
            [39, "c64b439c9a4f596f7efd"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_ef06d49e": [
        "a5_rig-5",
        0.5,
        "oar_robocurve_e100a6da1ea240035d51",
        [
            [0, "d2ba2ff7250d04fdea1d"],
            [11, "0099223fa5302f866667"],
            [22, "982b9b022d9c6f01ced1"],
            [32, "3b1df4c1a85cc16dbdee"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_b64bbf2e": [
        "a5_rig-6",
        0.83,
        "oar_robocurve_827a7368fcb0e283e639",
        [
            [0, "5cb43e924422996a4858"],
            [20, "9a34f64b351ea68b718f"],
            [39, "643299ce49bfad960b96"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_a5629ace": [
        "a5_rig-2",
        0.5,
        "oar_robocurve_77351391d680a175f3e3",
        [
            [0, "0ac9c703e5f07b9c7c41"],
            [18, "48613340f370a58bac48"],
            [36, "33d8eaca00f454ae2e1b"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_dec7ad96": [
        "omen_rig-6",
        0.2,
        "oar_robocurve_bd07c5a74d023b8bf853",
        [
            [0, "34dc2286cc36819dc27f"],
            [13, "f48d473863d347774acf"],
            [27, "8ece81e1936e1304ffa1"],
            [40, "d55db77e1c7c2d9809ed"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_dfca3f9f": [
        "omen-2_rig-4",
        0.75,
        "oar_robocurve_3df1ba92625e7c07dbfa",
        [
            [0, "9a03b6d2195b12e972f0"],
            [13, "bfca297641ca89f63c45"],
            [27, "40c4b01079f25144de61"],
            [40, "9bd15325c4260eb092a9"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_80e142b1": [
        "a5_rig-5",
        0.75,
        "oar_robocurve_7f61f4f833145b7d8103",
        [
            [0, "dd4c917360f214140b0d"],
            [13, "721d80e831009a7408d0"],
            [26, "e89f2c92e35a995c25ad"],
            [39, "17ead66b4b153f66b2d3"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_97e22f69": [
        "omen-2_rig-1",
        0.9,
        "oar_robocurve_39f384058a27a7bb9886",
        [[0, "6adb03061995b37b5167"], [40, "79b2e7919712a62eae9f"]],
    ],
    "robodojo-omen_rig-6_adhoc_762b0ebf": [
        "omen_rig-6",
        0.83,
        "oar_robocurve_bf9ad436d16373e98649",
        [[0, "4040ddc3a5ec221068cd"], [38, "8281b4423222cf5b95ad"]],
    ],
    "robodojo-a5_rig-4_adhoc_1db6c0cb": [
        "a5_rig-4",
        0.83,
        "oar_robocurve_3012d4d1fd6a7704d11f",
        [
            [0, "72c255d926bf9f33dd61"],
            [20, "f7e3ca3a8061e6b51532"],
            [39, "58727e5089ad18cda4af"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_1cacd0d0": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_23be75a7112f5a2dd87a",
        [[0, "365f278a2d6f505cc57e"], [33, "8deb4499f1c6a1b96e9f"]],
    ],
    "robodojo-omen-2_rig-2_adhoc_e85755c1": [
        "omen-2_rig-2",
        0.1,
        "oar_robocurve_4ed6d52882ceed3f5275",
        [
            [0, "d71cf1f64468ff943cda"],
            [12, "49ec78419b1b59c97d7a"],
            [25, "0e30e01353a1706174d9"],
            [37, "8d35e45a64d5e4246404"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_2240db75": [
        "a5_rig-5",
        0.2,
        "oar_robocurve_61ff38312920f4a9d5ad",
        [
            [0, "818c5773c0767d30518e"],
            [9, "0101b2eef87d84875d66"],
            [18, "8ae8f95fbc25aed1cda4"],
            [26, "39853b13568a09b985dc"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_22823f91": [
        "omen-2_rig-5",
        0.2,
        "oar_robocurve_b28ebc84a9c6406fadb3",
        [
            [0, "72871266cdd0f31e5341"],
            [10, "9abff9ea63e1fb817856"],
            [21, "413b087dbcd730a6e143"],
            [31, "fe20bd7a1d8ee6bf7251"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_bf900d10": [
        "a5_rig-1",
        0.1,
        "oar_robocurve_ec59445bba6fb8c11f29",
        [
            [0, "ec44ee7f665064e310b1"],
            [12, "6ee6f9a112e8e7ef8c96"],
            [25, "7664eb8374ef9e09ed4d"],
            [37, "28901f9b9703b5b743dd"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_7729c7dc": [
        "a5_rig-4",
        0.66,
        "oar_robocurve_0a79948e83d95af6eb76",
        [
            [0, "39449cc38deb6687419e"],
            [19, "ff0d1fbf7ca1f8c6e0f8"],
            [38, "e8e66aad560f56455a2c"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_812309e4": [
        "omen_rig-2",
        0.1,
        "oar_robocurve_7973666a0f8ed3f853f5",
        [
            [0, "482180e6cea79b7ea6b4"],
            [12, "0e87d109adb296281a07"],
            [24, "c9a8d91f552f5d4ec7f7"],
            [35, "3d310d2673f56849e769"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_a30071a4": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_771acfeabea877a4098d",
        [
            [0, "e24da1c87203c452aa10"],
            [20, "36bb30f2f0de216ba88f"],
            [39, "36e677414da716bb3350"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_8557046a": [
        "omen-2_rig-1",
        0.3,
        "oar_robocurve_775f2a69c2311e12d49a",
        [
            [0, "99c229b52415edf7539c"],
            [20, "eed214489561b3a4fd58"],
            [39, "18c3fbcaf614ec2d661a"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_d1963204": [
        "omen_rig-6",
        0.67,
        "oar_robocurve_acb8ab44e411ab57adcb",
        [[0, "e48c12012a0ffbed701e"], [39, "6dbc6b7309cc03442a0e"]],
    ],
    "robodojo-omen-2_rig-1_adhoc_e38729e4": [
        "omen-2_rig-1",
        0.5,
        "oar_robocurve_b423908d6f73e47123b7",
        [
            [0, "471e5c820eaaeba4eb10"],
            [13, "49ec63b991df73468e19"],
            [26, "2838189f0137293527bd"],
            [39, "b230b7d1ca0986c3708f"],
        ],
    ],
    "rdc-agy-helium-a98b5db0": [
        "rig-24",
        0.25,
        "oar_robocurve_4244705216e924fdc588",
        [
            [0, "1ed1875e14be4919d256"],
            [13, "dc2a3e4a73f7394a2c41"],
            [26, "cc6f6874f4fa57649e49"],
            [38, "2f163ac6e058ceea9bb2"],
        ],
    ],
    "rdc-agy-helium-b930a8d9": [
        "rig-10",
        0.33,
        "oar_robocurve_e37aa7aaafd1b1fc376c",
        [
            [0, "163f818d16b2aeda32e0"],
            [18, "d6e1bf6fc8d3807cebad"],
            [36, "15140b952eb1a1c744a0"],
            [54, "53dce361037eb65365e2"],
        ],
    ],
    "rdc-agy-helium-08cecafa": [
        "rig-9",
        0.2,
        "oar_robocurve_b1afdcb2fb04b3480694",
        [
            [0, "1e797ea3413ec29d4a33"],
            [13, "66f110e93369e493da90"],
            [26, "3a8b3e4b0e8707efbbaf"],
            [39, "2f0679f3f3d000e80e98"],
        ],
    ],
    "rdc-agy-helium-8cb80064": [
        "rig-8",
        0.5,
        "oar_robocurve_1564f744bcc83fe833cd",
        [
            [0, "4c9eb27973ff034ae26e"],
            [11, "22860d01f7556e4863a2"],
            [22, "9675a512f09dd3aee25c"],
            [32, "ce4358dde1d1bad62b5f"],
        ],
    ],
    "rdc-agy-helium-3a17f4c3": [
        "rig-7",
        0.1,
        "oar_robocurve_fc4473d42365259710dc",
        [
            [0, "b4454518e49d8f6c6571"],
            [9, "00e474c98e1966ee78c8"],
            [18, "db8391d368acf7478b25"],
            [26, "6493aec45da33a5ad405"],
        ],
    ],
    "rdc-agy-helium-8fb19368": [
        "rig-7",
        0.1,
        "oar_robocurve_5c07b981dc825fc84079",
        [
            [0, "f03e45b9d51bf9685d05"],
            [12, "9449360d490c25dd57ee"],
            [24, "ed598e63ae781e70c37a"],
            [35, "bc10c38776d94c1f268c"],
        ],
    ],
    "rdc-agy-helium-9450147b": [
        "rig-20",
        0.2,
        "oar_robocurve_2029129bf282f1d46649",
        [
            [0, "b2fd4f5e8fc0965f1acb"],
            [7, "4c9b6ea25d66dbcef399"],
            [15, "c0a0f0726f25b4f7fde6"],
            [22, "72d54bf552b56683cf22"],
        ],
    ],
    "rdc-agy-helium-6f43b572": [
        "rig-10",
        0.17,
        "oar_robocurve_1e9604c95f9faae414a9",
        [
            [0, "66c65517387b0c2feba2"],
            [8, "da35adafb97d3fa01751"],
            [16, "d4ae59762d85670c3fab"],
            [23, "381d3fccb1fcd237c939"],
        ],
    ],
    "rdc-agy-helium-501e24ee": [
        "rig-8",
        0.5,
        "oar_robocurve_f58b1b7d139c4f64eadb",
        [
            [0, "1e5c12f48843948f290e"],
            [9, "aeff825af68fa025dde2"],
            [18, "d87fe32aacc5a1add039"],
            [27, "b52ff43430a080a1c179"],
        ],
    ],
    "rdc-agy-helium-a70ef1e1": [
        "rig-9",
        0.5,
        "oar_robocurve_6881b980a6b8085df0a4",
        [
            [0, "088a0b2d13d705e9f52b"],
            [15, "cae0f79b49f1edca126d"],
            [30, "aa2084959cb04b382a3f"],
            [45, "8b7d0abcf670cd93f016"],
        ],
    ],
    "rdc-agy-helium-6b212cd8": [
        "rig-19",
        0.5,
        "oar_robocurve_6d6c8dde249c60eaa782",
        [
            [0, "a735ea0b0f800f3e2a24"],
            [10, "7311a3b99d44558aa97c"],
            [20, "92a8b3fc3b1844f9c268"],
            [29, "1c6fd52731abb003d90c"],
        ],
    ],
    "rdc-agy-helium-a183e002": [
        "rig-7",
        0.1,
        "oar_robocurve_042e5cbeae8964e94455",
        [
            [0, "d84721d01f17b9e45fcf"],
            [17, "3980d7fbf57d70cc6f4c"],
            [34, "d55e75fb8f3be3cb8b8c"],
            [50, "a4760239ec1dbf975402"],
        ],
    ],
    "rdc-agy-helium-7bab7fe8": [
        "rig-20",
        0.5,
        "oar_robocurve_62f3f9f57e9af9813c9a",
        [
            [0, "10c2726b65c0fee20ebc"],
            [13, "3197424d1f3438cdd531"],
            [26, "088d2e2486b0852de3fc"],
            [39, "799c996fb9791667d722"],
        ],
    ],
    "rdc-agy-helium-0be35769": [
        "rig-10",
        0.33,
        "oar_robocurve_59fdcfab1ac9f6a990db",
        [
            [0, "ee6d5919f7fb906df9dc"],
            [10, "1fe371209a64ae6e6100"],
            [21, "0a6f3aeccab819fbdf95"],
            [31, "d9b0ef4f6cb0159b6422"],
        ],
    ],
    "rdc-agy-helium-0eb6281c": [
        "rig-11",
        0.55,
        "oar_robocurve_f172f5d78738c2c87c74",
        [
            [0, "d88a5f68f0df3a2e46f1"],
            [16, "2c0f6a6a5509fa8e1451"],
            [33, "46afa1a94fbc85ae45d4"],
            [49, "7d83ff0e69d240773c09"],
        ],
    ],
    "rdc-agy-helium-6751eaa6": [
        "rig-20",
        0.2,
        "oar_robocurve_f09ecaa0121f69984f22",
        [
            [0, "3876f39ee71fd551aff2"],
            [18, "683b57eae0232d234c21"],
            [37, "1fbfce01628715c96954"],
            [55, "ba41a2e9b7ce5608cd86"],
        ],
    ],
    "rdc-agy-helium-ab482502": [
        "rig-7",
        0.7,
        "oar_robocurve_b10b5f3da011183361c0",
        [
            [0, "2b3a7283f160a0b868fa"],
            [6, "622405c09ee37f558207"],
            [12, "3433cb686432b42ff9ba"],
            [18, "db772d90b989e97899a4"],
        ],
    ],
    "rdc-agy-helium-d017ad5a": [
        "rig-7",
        0.1,
        "oar_robocurve_e0cf71f3c819f9e2c796",
        [
            [0, "2e7ee606bc04da1aa0bc"],
            [11, "211527228f4aff3e7a0a"],
            [23, "94a895f7ff944643b1da"],
            [34, "752a0cd91ed0a0e777b4"],
        ],
    ],
    "rdc-agy-helium-bc76982d": [
        "rig-11",
        0.4,
        "oar_robocurve_4e8fcac377c07eb3ace0",
        [
            [0, "e83d0045bdcb3b3519bb"],
            [7, "d651f3514e56cc660212"],
            [14, "bf6b7ebf43d28c40b1fd"],
            [21, "31707254771e0160eff9"],
        ],
    ],
    "rdc-agy-helium-c4aa64b2": [
        "rig-7",
        0.5,
        "oar_robocurve_3af3550945c3f34264d5",
        [
            [0, "fb887ba4eca14b026239"],
            [9, "7ff0ece546e37dfc7ab9"],
            [18, "d9cba2d58d4d20ea7f2e"],
            [27, "a7ce49c615a2c930369f"],
        ],
    ],
    "rdc-agy-helium-14bb322b": [
        "rig-8",
        0.75,
        "oar_robocurve_a9f24ef7df928a2587fe",
        [
            [0, "3657d3bc78a87c761563"],
            [12, "1a72d5e53de4097d1e84"],
            [24, "0d5dbb96eceff15558bf"],
            [36, "4dc338fd76512d8b5bff"],
        ],
    ],
    "rdc-agy-helium-9b172c5a": [
        "rig-12",
        0.5,
        "oar_robocurve_7adfd66c056c6ce9c9de",
        [
            [0, "fc13035aef6f4b363fa9"],
            [10, "2316c3ec6a6a2765a67b"],
            [20, "c45cdf26d3fe166a1470"],
            [29, "cce0fa35d6dee62afe44"],
        ],
    ],
    "rdc-agy-helium-dc49c0c0": [
        "rig-12",
        0.5,
        "oar_robocurve_7a73cf627a8136a3f972",
        [
            [0, "fd47384b743d0daf0013"],
            [9, "76aecc02b8166092879d"],
            [18, "5103e52ab810475f32aa"],
            [27, "24d826eda5ca63c63da5"],
        ],
    ],
    "rdc-agy-helium-516b88bf": [
        "rig-10",
        0.17,
        "oar_robocurve_c07c1235c8cdc8530861",
        [
            [0, "af63a382467543b5b8c0"],
            [11, "3d2d1e29e60f60d58ef0"],
            [22, "c3fc2f56bc453650fbc7"],
            [32, "533269bd75ac603af0a7"],
        ],
    ],
    "rdc-agy-helium-9ab0eca9": [
        "rig-12",
        0.5,
        "oar_robocurve_619b07250a9c01b153e0",
        [
            [0, "c3319f9642ad6cff76b8"],
            [13, "8d546af61cbca81208de"],
            [27, "e4189a1972fbf74e3ea3"],
            [40, "ec11f377462bb3d4802b"],
        ],
    ],
    "rdc-agy-helium-8404c3a7": [
        "rig-12",
        0.5,
        "oar_robocurve_0d7969f0fc7f9907107b",
        [
            [0, "0bd5242869cef304912b"],
            [9, "52105f6d8f84c60f4765"],
            [19, "1adc8cbb6c12ec325651"],
            [28, "973ac270f2481a8bae9a"],
        ],
    ],
    "rdc-agy-helium-3b2de54a": [
        "rig-8",
        0.25,
        "oar_robocurve_537fefcb7b01b1049ab7",
        [
            [0, "e616b83fd13b67e0355c"],
            [12, "e75b083f7732b6a18392"],
            [24, "cd0972a712e0a80c8454"],
            [36, "c068a5b3ddc791e18f60"],
        ],
    ],
    "rdc-agy-helium-465be52f": [
        "rig-10",
        0.5,
        "oar_robocurve_1dbd56e9f1450d1f70f2",
        [
            [0, "174c4b7ab1dcb4ed88dd"],
            [13, "69d3e1967164579bb88a"],
            [26, "deaa3113928ed885241b"],
            [39, "ae743d5daaf80ebbe2ef"],
        ],
    ],
    "rdc-agy-helium-797f1df2": [
        "rig-8",
        0.25,
        "oar_robocurve_6a91a60ba59a21a48fba",
        [
            [0, "b9105eaed0d9624b4424"],
            [12, "46507e72bf8e177cb78f"],
            [24, "70e7cb2341f26a28b975"],
            [36, "a16ced669497bfd8d630"],
        ],
    ],
    "rdc-agy-helium-1a115218": [
        "rig-11",
        0.25,
        "oar_robocurve_5f48fe0d286f3edb3640",
        [
            [0, "0814426ee98c16bd36de"],
            [12, "ee17f8d362e88260c462"],
            [24, "1729da836c4527841508"],
            [35, "29c17beb5bf553c7cb86"],
        ],
    ],
    "rdc-agy-helium-5db88738": [
        "rig-10",
        0.33,
        "oar_robocurve_a744fd29c12c40ea31a6",
        [
            [0, "8cfd22152cfda8efe6f7"],
            [6, "07e3333c256de4963fe4"],
            [13, "32478c5da7f49dc572ec"],
            [19, "f4032a226e543d17ab9b"],
        ],
    ],
    "rdc-agy-helium-39d3baf9": [
        "rig-12",
        0.5,
        "oar_robocurve_7ddec85f4a937202202f",
        [
            [0, "8c0f0ea9baf4aadfaf16"],
            [11, "8dddcf52bf2f2e2c142a"],
            [22, "98ef8c90adc2ec33a5d1"],
            [33, "e8b8200ef150d7ebc1f4"],
        ],
    ],
    "rdc-agy-helium-f5568e96": [
        "rig-24",
        0.4,
        "oar_robocurve_c65de7ec995116def8b5",
        [
            [0, "fbb2aea036b477d6cbfd"],
            [8, "482a78a3cefe99c0b6fc"],
            [16, "a3c53af191968cbaf990"],
            [24, "9d017b63d87675034edc"],
        ],
    ],
    "rdc-agy-helium-0a51806a": [
        "rig-7",
        0.3,
        "oar_robocurve_09c2155c2bead27784ef",
        [
            [0, "e41255cc2e728a497a84"],
            [11, "5852e6b819ac4c01db71"],
            [23, "e12cd09d82eb2265541b"],
            [34, "6f778b7d26bbe45fdf50"],
        ],
    ],
    "rdc-agy-helium-564e8a51": [
        "rig-8",
        0.5,
        "oar_robocurve_dfedfda7b440b78497f1",
        [
            [0, "60028149ff2ce783c264"],
            [7, "ef793f2f72690333a479"],
            [14, "fec3ecd893c739781262"],
            [20, "a800b005b9fcc2fca2e8"],
        ],
    ],
    "rdc-agy-helium-3d85009b": [
        "rig-7",
        0.5,
        "oar_robocurve_5daaa10e5cffa4a70422",
        [
            [0, "ee43d3089700f928154c"],
            [8, "b8804920ade27454eb4f"],
            [17, "6c87db3ffe293093434b"],
            [25, "67bc2ad1c31cab553894"],
        ],
    ],
    "rdc-agy-helium-39b812ec": [
        "rig-9",
        0.2,
        "oar_robocurve_ebf9c1026bb966055e76",
        [
            [0, "8b922ba202be8dfe82c5"],
            [10, "306bced3bc1713e1409c"],
            [21, "1c250d5b56042300aae3"],
            [31, "1911e49407cc9fccb3d0"],
        ],
    ],
    "rdc-agy-helium-517e77c0": [
        "rig-20",
        0.5,
        "oar_robocurve_6f36a3889a81af2bcb0f",
        [
            [0, "a15906af3c65c5056053"],
            [15, "d50f84bd5e2d593c5a94"],
            [30, "65dc7dd48821f3bd5d28"],
            [44, "3eb25ea799d9ba64634c"],
        ],
    ],
    "rdc-agy-helium-3bd4ef35": [
        "rig-10",
        0.34,
        "oar_robocurve_fbdbec8b3c854ea8ce37",
        [
            [0, "7af0082f865ad9b4ef64"],
            [13, "3e25c706593cb54bab4d"],
            [26, "2dc564b98082786ddfd1"],
            [39, "509a6bb8d8f1ff857293"],
        ],
    ],
    "rdc-agy-helium-49d0ced6": [
        "rig-7",
        0.5,
        "oar_robocurve_8f19b015412789d7aca9",
        [
            [0, "ca2acda09fb2ca92affc"],
            [9, "e595c5d828f5974630a6"],
            [18, "4eceabd95593cefcbf64"],
            [27, "2a7d96073d63974bdb0a"],
        ],
    ],
    "rdc-agy-helium-c0946cd1": [
        "rig-8",
        0.5,
        "oar_robocurve_f7ea71b03647775e7544",
        [
            [0, "99e5b58e78c96aba06f5"],
            [10, "dbf85e03ebdd19dc07aa"],
            [21, "3d553a3549f3be39b438"],
            [31, "b67d1226af6f9c536a11"],
        ],
    ],
    "rdc-agy-helium-d90bce02": [
        "rig-7",
        0.1,
        "oar_robocurve_72af7c17e0f2b16c40a9",
        [
            [0, "4b3988a193e18c85e946"],
            [10, "d6415b15d82c4b2204ab"],
            [20, "d9557e7cf6ca88392b26"],
            [29, "280f0cddce2da3125950"],
        ],
    ],
    "rdc-agy-helium-38e7a017": [
        "rig-10",
        0.17,
        "oar_robocurve_cd4cce6acf865d6735df",
        [
            [0, "09d4c749885a25cc2fa2"],
            [10, "d2566e481ab442435469"],
            [21, "30411a73fbf4eb700e9c"],
            [31, "2503fa12104df7409487"],
        ],
    ],
    "rdc-agy-helium-31521d73": [
        "rig-24",
        0.4,
        "oar_robocurve_ce858991ed11f094ecf5",
        [
            [0, "ae7f6c6c8ead8e35e182"],
            [7, "1e5020bd4efec11bbcd5"],
            [15, "0113891cb171902385fa"],
            [22, "24bd2a92b982b61f1961"],
        ],
    ],
    "rdc-agy-helium-712062af": [
        "rig-10",
        0.17,
        "oar_robocurve_883c677afeffa9e75c48",
        [
            [0, "a1f432a4ced22c6f0852"],
            [10, "e7c4424306a68b1301a8"],
            [20, "8f4bd17004fd336b2643"],
            [29, "31e898d011f727f042d5"],
        ],
    ],
    "rdc-agy-helium-8a8658e6": [
        "rig-7",
        0.1,
        "oar_robocurve_2464cb504f04760cda59",
        [
            [0, "e3e70b3e26ed4d6c34a9"],
            [12, "a51a6b4f4022bf7666cc"],
            [24, "8227e530d8f1e620c27d"],
            [35, "c73f67bc5fd74725259d"],
        ],
    ],
    "rdc-agy-helium-4db6af75": [
        "rig-10",
        0.17,
        "oar_robocurve_2a466cfe015b918fbc6f",
        [
            [0, "02085bbf9f10fd52455a"],
            [13, "9bd7053f588d95eb72fd"],
            [27, "8cf5892c13467b45d130"],
            [40, "d81ee840e1192dd1d03d"],
        ],
    ],
    "rdc-agy-helium-ee61f7a1": [
        "rig-8",
        0.25,
        "oar_robocurve_3a5e10e10981a257dbec",
        [
            [0, "a779101d4ec4b71447e6"],
            [9, "a04ea14cbbd4ad7135cf"],
            [18, "8a5c7097be5c3cd3b552"],
            [27, "65080d71378c1519a619"],
        ],
    ],
    "rdc-agy-helium-e208976e": [
        "rig-10",
        0.33,
        "oar_robocurve_692162b9c0f5f6b846a0",
        [
            [0, "68e0cadd86c9d9154748"],
            [16, "60cb2aa325f2c79f28e8"],
            [32, "fdc8df11bc305f1f91f6"],
            [48, "e255c1ca8a1cd2fc262d"],
        ],
    ],
    "rdc-agy-helium-d2149738": [
        "rig-8",
        0.25,
        "oar_robocurve_b40e1f5b7d2dcb4eb9f7",
        [
            [0, "bfe88c118d0a17557177"],
            [11, "eadf5920b243aec1deac"],
            [22, "2c7baa6620b4d8f842da"],
            [33, "74e816ded6e64e8427a7"],
        ],
    ],
    "rdc-agy-helium-86e7f74c": [
        "rig-11",
        0.25,
        "oar_robocurve_4ad347608a7c355e4881",
        [
            [0, "8001bcdabcf6e62078ea"],
            [12, "174cd6fbd393efbebf7d"],
            [24, "4da2e62cc4f11c86d917"],
            [36, "4b947686fd5dd3f16b87"],
        ],
    ],
    "rdc-agy-helium-ca8d9960": [
        "rig-7",
        0.5,
        "oar_robocurve_301e7f344526f73c244c",
        [
            [0, "f0f249eae5095d4bc3e9"],
            [13, "02e3dc4c4a45b4f77c77"],
            [26, "9d736c32ec88ccb99b76"],
            [38, "4ca5702d236fe04c39d1"],
        ],
    ],
    "rdc-agy-helium-e36488db": [
        "rig-10",
        0.17,
        "oar_robocurve_ca6abeab443c40d691ef",
        [
            [0, "638e8375f5ee9bcd52f4"],
            [12, "64b894fcefe32111b1df"],
            [25, "a52d759dc9a591f9aeda"],
            [37, "1d570e3d979dc66d8fe2"],
        ],
    ],
    "rdc-agy-helium-5c2847d9": [
        "rig-22",
        0.5,
        "oar_robocurve_fe1adf694ebc50f74d13",
        [
            [0, "89e768e75d8d26d16e03"],
            [15, "ae624d755846c78f504f"],
            [31, "f9bba6e27017cb1b6109"],
            [46, "6c63116e39249350b1fa"],
        ],
    ],
    "rdc-agy-helium-21ae24d0": [
        "rig-8",
        0.5,
        "oar_robocurve_cdbbec641925f4a2e4b8",
        [
            [0, "a90c85ad5c9dacf027a4"],
            [11, "ef194901d7a2017ee7ba"],
            [22, "5780d17c3889d56aed4b"],
            [33, "19cbbde6375dc81a0737"],
        ],
    ],
    "rdc-agy-helium-674142fd": [
        "rig-10",
        0.66,
        "oar_robocurve_b0f2fefc08f9f9f938cb",
        [
            [0, "acbea25805bc0f1ae25f"],
            [13, "c234cc2365c5122d93e6"],
            [26, "0e66986436cc12f82c27"],
            [39, "412de3cfa598a68a3590"],
        ],
    ],
    "rdc-agy-helium-5111157d": [
        "rig-10",
        0.5,
        "oar_robocurve_05474a9541770d3addb5",
        [
            [0, "974a4af4db3aa0764c32"],
            [13, "83471e8114cb4598a549"],
            [26, "586e51c619b6a3d5e162"],
            [38, "9e173af30f518774b04c"],
        ],
    ],
    "rdc-agy-helium-2c9a4cfc": [
        "rig-10",
        0.33,
        "oar_robocurve_89ac35b780bc717526fa",
        [
            [0, "84f86055856e28dd7594"],
            [12, "f6a26b518da3ddcbb5ee"],
            [24, "435f1c681b1602c14506"],
            [35, "2a0f39a6a5e43f8cc9ae"],
        ],
    ],
    "rdc-agy-helium-2efc3547": [
        "rig-19",
        0.5,
        "oar_robocurve_1390de531719f5492513",
        [
            [0, "e2bc3e8fc88505bc7a33"],
            [17, "b21e759fce4d3be5b373"],
            [35, "2045232bb7c0a70a743e"],
            [52, "e0d0a6ca2a0defb86549"],
        ],
    ],
    "rdc-agy-helium-69956a42": [
        "rig-9",
        0.2,
        "oar_robocurve_099189b90641643859df",
        [
            [0, "c3f944d2d3ce99a6a047"],
            [16, "5b0bc5ec8b33424be184"],
            [32, "d09aedb8d90e4f46bdae"],
            [48, "229880ad81f557d054c2"],
        ],
    ],
    "rdc-agy-helium-0585b871": [
        "rig-19",
        0.5,
        "oar_robocurve_fce80e087f323e2f5c4f",
        [
            [0, "2ee4b74e4b852fecc852"],
            [11, "951b847b59019ddcc5f6"],
            [22, "c5bb9c8a0bdd5d122908"],
            [32, "e211c6225bc2349d6843"],
        ],
    ],
    "rdc-agy-helium-987ca764": [
        "rig-8",
        0.25,
        "oar_robocurve_63a8eddbac333a40fd57",
        [
            [0, "c6d0da977f7574e38d58"],
            [9, "44014e235113dc603b1a"],
            [18, "c046b9914338c5fd6a4f"],
            [27, "56df6fcd30d9094e3e5b"],
        ],
    ],
    "rdc-agy-helium-c3a3af19": [
        "rig-8",
        0.75,
        "oar_robocurve_2231ae510aa910a260da",
        [
            [0, "cb778a663b36029c6465"],
            [19, "4a571f87a9ae9bf2f33c"],
            [38, "5dc698a6542ad0ed8861"],
            [56, "6248a89e5367523bfaa7"],
        ],
    ],
    "rdc-agy-helium-aa703d2d": [
        "rig-19",
        0.5,
        "oar_robocurve_7a9e89bf303fffd922f4",
        [
            [0, "d7f23ab46fe24bcf92a8"],
            [14, "b9de702c2d5d72cce1a8"],
            [28, "3271de0d63af1fa38451"],
            [41, "ac37735249dfa6472c89"],
        ],
    ],
    "rdc-agy-helium-b91a8136": [
        "rig-21",
        0.25,
        "oar_robocurve_e5634a54ee030afe8bdb",
        [
            [0, "31b439c7b770f8daa28d"],
            [7, "c64d6c5ff510354597d6"],
            [14, "ae5f0ffc715cea88a484"],
            [21, "d7267b5c49ab757dec98"],
        ],
    ],
    "rdc-agy-helium-2cb175fa": [
        "rig-9",
        0.5,
        "oar_robocurve_64ad952d376f330764a8",
        [
            [0, "f825024ecb6cf7677b2f"],
            [12, "24f896d559e66346f93f"],
            [25, "49a8645bc25aeed1ef9e"],
            [37, "289092e95abf7f90bfb3"],
        ],
    ],
    "rdc-agy-helium-e9247abc": [
        "rig-8",
        0.5,
        "oar_robocurve_b833c52ab8336a3639c5",
        [
            [0, "45c19311a74cddd675b5"],
            [12, "48cc41a143df013f234c"],
            [24, "71242cebcd61c1d39e85"],
            [36, "797fdc15cdee6dd24dbf"],
        ],
    ],
    "rdc-agy-helium-1d18b512": [
        "rig-8",
        0.75,
        "oar_robocurve_5bc7a5e011abbf82ef66",
        [
            [0, "7e39806547a4ef0b9938"],
            [12, "1d257047194c03469d69"],
            [24, "7b609054c5e8437797d5"],
            [35, "fa3a4b142f947c477367"],
        ],
    ],
    "rdc-agy-helium-5367435f": [
        "rig-24",
        0.25,
        "oar_robocurve_89c3fc0eae928be4ede1",
        [
            [0, "f7d515e81551bbd69b26"],
            [13, "d595f35e7a04528ce961"],
            [26, "f085f638614bde2ca6bc"],
            [38, "290dc0f336ce0f72cb1c"],
        ],
    ],
    "rdc-agy-helium-5846ea09": [
        "rig-10",
        0.17,
        "oar_robocurve_dde7b85532253034c05f",
        [
            [0, "56ef4aae2bde34ac04ce"],
            [13, "7212920d09071a7ae2b2"],
            [26, "1b715af1f507039264d0"],
            [39, "100df33d6e92d35c95f0"],
        ],
    ],
    "rdc-agy-helium-6ade9c81": [
        "rig-12",
        0.5,
        "oar_robocurve_e6e9f2f85cfbfd5228e1",
        [
            [0, "fa50e7d28d51c8dd18e7"],
            [11, "326678f0898bb5a26066"],
            [23, "85d5b0870964017a293b"],
            [34, "c654eff24efeb095c8bc"],
        ],
    ],
    "rdc-agy-helium-5f09a02c": [
        "rig-19",
        0.5,
        "oar_robocurve_8b149fc5d1325c44ac74",
        [
            [0, "0ce9fbd7763eb65d0e29"],
            [8, "2bfbadac74b74cd9154e"],
            [17, "2eefb729dbcb718ebe96"],
            [25, "b656854666c2e9f71140"],
        ],
    ],
    "rdc-agy-helium-0a2e8be0": [
        "rig-20",
        0.2,
        "oar_robocurve_78b1caecfdbed461c921",
        [
            [0, "94f541acf2683c49a7d9"],
            [11, "156874843c9546bc1d5b"],
            [22, "f306b53b36d021f82044"],
            [32, "f6305db9e6758f16ab22"],
        ],
    ],
    "rdc-agy-helium-1fbdcad9": [
        "rig-10",
        0.17,
        "oar_robocurve_b4e1c75d048c008e18eb",
        [
            [0, "0fa2c5a19cc3e889e763"],
            [13, "c56106fffdd8df32e7af"],
            [26, "8d174d488fc895d2b0e1"],
            [39, "f36443b2d207a45a6e8a"],
        ],
    ],
    "rdc-agy-helium-a552ffeb": [
        "rig-9",
        0.5,
        "oar_robocurve_3397c5235bf969324ad5",
        [
            [0, "b1aa656f7bb3b666d22a"],
            [15, "a2d9f814c128c96cb0a4"],
            [31, "3c2f48d9796f5d90efad"],
            [46, "4f7f9297c7894c308a67"],
        ],
    ],
    "rdc-agy-helium-96c7889b": [
        "rig-21",
        0.25,
        "oar_robocurve_69659ff6e2dc26e0953b",
        [
            [0, "4e31e8977f62f369b5c3"],
            [13, "dc3b00e561adc74a8e48"],
            [27, "b667ad7cea3f8ab13f3d"],
            [40, "7d70267b292dc1eaf797"],
        ],
    ],
    "rdc-agy-helium-43336b89": [
        "rig-11",
        0.4,
        "oar_robocurve_3f050e2058d4a5583b90",
        [
            [0, "7627d4754e3524998701"],
            [12, "64ea5b7d9e3b95f7e3bd"],
            [24, "6c4c90e7198b7bbcb948"],
            [36, "d67ac8fa1a5ed8757228"],
        ],
    ],
    "rdc-agy-helium-157c6baf": [
        "rig-8",
        0.25,
        "oar_robocurve_22e7ed6dc36ea1922948",
        [
            [0, "c8204b3e64897b667cce"],
            [14, "a05fbfbaa6b40079f528"],
            [28, "cadf59e8c78932b11639"],
            [42, "9c4546659bab5297fdea"],
        ],
    ],
    "rdc-agy-helium-c13b6191": [
        "rig-21",
        0.4,
        "oar_robocurve_39462d87e0607a3e1554",
        [
            [0, "d850f4502869fe8325f2"],
            [12, "842937d258c9d7375270"],
            [24, "7055405cb758d9233a76"],
            [36, "2c7d8a697544fc609287"],
        ],
    ],
    "rdc-agy-helium-cb899ece": [
        "rig-10",
        0.5,
        "oar_robocurve_fce6cfb309c85bcb9f6a",
        [
            [0, "5c5434bf7a480ede3b25"],
            [9, "6a4aa69bdf3eaa4dba45"],
            [18, "cf0d520dc76381839f7a"],
            [27, "b7f45ca9ef63e2dd3b52"],
        ],
    ],
    "rdc-agy-helium-fba8106e": [
        "rig-10",
        0.5,
        "oar_robocurve_d540fdc2005662b4be52",
        [
            [0, "0d090fd0d2508378f2cb"],
            [13, "6838f091a004b31bfb40"],
            [27, "d4ed2f41e2260c60e2e1"],
            [40, "bf8000d2fea2e1326daf"],
        ],
    ],
    "rdc-agy-helium-9595e34e": [
        "rig-11",
        0.25,
        "oar_robocurve_9c842c2945d101a72b00",
        [
            [0, "f4292db92e49c01c8fb5"],
            [9, "dce6b6855632dfc06639"],
            [18, "2170e6ec594f496df4fe"],
            [27, "e3793a50c2796af38c2b"],
        ],
    ],
    "rdc-agy-helium-f7aecfa5": [
        "rig-23",
        0.5,
        "oar_robocurve_71b8ae22ba6ec7ec7a02",
        [
            [0, "636124ccb585c5a331b7"],
            [11, "f9ea46ddf004fe2f7b67"],
            [23, "97213d0c4ff5cd0fedde"],
            [34, "1fa313075206662ed642"],
        ],
    ],
    "rdc-agy-helium-20b63779": [
        "rig-7",
        0.3,
        "oar_robocurve_38742378920ef0023dee",
        [
            [0, "6cee1b12471148ce73f4"],
            [7, "70c3bc01bd644db7b217"],
            [14, "4081b41e63346fa2d7ea"],
            [21, "2d2762740314bdac3195"],
        ],
    ],
    "rdc-agy-helium-709c4fe9": [
        "rig-10",
        0.33,
        "oar_robocurve_ae513cf3c2409b904171",
        [
            [0, "26c26db3c9a742db2e89"],
            [6, "07883cf6c90412efde1f"],
            [13, "a382eef4edb8befad346"],
            [19, "f7f9855139ba0fce38c3"],
        ],
    ],
    "rdc-agy-helium-021e2724": [
        "rig-11",
        0.25,
        "oar_robocurve_b9db9148148223b1d933",
        [
            [0, "034acce59b42fc4805fe"],
            [15, "236f0eab78fd2458a030"],
            [31, "d19a054e2f823c5b5428"],
            [46, "db058a30d087871ff73b"],
        ],
    ],
    "rdc-agy-helium-50e0b309": [
        "rig-11",
        0.25,
        "oar_robocurve_d2d7ec98a3e1bf3b8ce6",
        [
            [0, "6937e177ecfc03b12ec7"],
            [11, "f2423b98b32a39a0cded"],
            [23, "c8d5e2824509fdbe078b"],
            [34, "db8c2f210417558456e7"],
        ],
    ],
    "rdc-agy-helium-7ccdfa96": [
        "rig-11",
        0.4,
        "oar_robocurve_a5b9ab3caab8989180b8",
        [
            [0, "d1d313b3f3bfb0f762e9"],
            [19, "33465f99342c5ea799e7"],
            [38, "c69fd9ae88cd9a0806a5"],
            [56, "62294b92985c29f202f5"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_7a3328c1": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_fb1528797d687452458c",
        [
            [0, "8e2c94ae958a2de9db1a"],
            [12, "15901b6b5aa6a74e9bed"],
            [24, "6efc1fb2276b936cf4e8"],
            [35, "e73a85a4e28283b345b7"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_fe0af816": [
        "a5_rig-5",
        0.5,
        "oar_robocurve_70c0d302a2f6dd7b4b46",
        [
            [0, "43c9d076e20d3e455187"],
            [12, "ebe095e53cbf5b5f8f65"],
            [24, "7cdf9e98ca0708db115a"],
            [35, "e87db0c81c7f1dac1479"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_f5a7dbe9": [
        "omen_rig-6",
        0.83,
        "oar_robocurve_4e39b4a89bcd1131d77f",
        [[0, "dd7796ed4787bccc294c"], [38, "7439c31a399b08e9ecbf"]],
    ],
    "robodojo-omen_rig-6_adhoc_dadb6e94": [
        "omen_rig-6",
        0.66,
        "oar_robocurve_97e9019bcf2df9cd8851",
        [[0, "538b01a52bc86197465b"], [34, "50e981a546839d33790e"]],
    ],
    "robodojo-omen_rig-6_adhoc_393277d5": [
        "omen_rig-6",
        0.5,
        "oar_robocurve_aeb9e0ec4ae3d38ccc8b",
        [[0, "d59342240112c2b7d685"], [39, "456530fbb3cc2811e008"]],
    ],
    "robodojo-omen_rig-6_adhoc_a404fc2c": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_ba2ab024519f399529e4",
        [
            [0, "b74b7760c7797c786d67"],
            [10, "c1b5103dbf78c36ee1c3"],
            [20, "b55f57e1e6560cac0a7f"],
            [29, "10ca890e764a5dfbdc66"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_4f063929": [
        "a5_rig-1",
        0.9,
        "oar_robocurve_0aa77191818ec527958b",
        [
            [0, "de87972c745374133097"],
            [19, "789eb654d7f1b449fb64"],
            [37, "2ae4a1ad3c0f0818efda"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_66c18d06": [
        "omen-2_rig-5",
        0.7,
        "oar_robocurve_092ac1a7fe54cb00e9e3",
        [
            [0, "b4ec358710908c4521eb"],
            [13, "8029b910e5fed30f0a9a"],
            [27, "295d677690fa0836186e"],
            [40, "a4a3455de7b5ef3c2e81"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_08b78072": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_3e06f069ede1e3ad8566",
        [
            [0, "67ced31a168444f6728a"],
            [20, "80cb5217c78b61c24540"],
            [39, "a0ead0fbfe56f4a53046"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_49323dfd": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_d5109cbb79c8ac666992",
        [
            [0, "56999db1d325b1bc930b"],
            [11, "871274f6319c27e489c2"],
            [22, "fcf1455bd84b0dc27da4"],
            [32, "43821135b937567dc7d1"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_afebb837": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_7e822e9e439ef091df6c",
        [
            [0, "388a2f50371541d90528"],
            [13, "ae482b004e43e4eb1bef"],
            [27, "4c1aec15096949733a75"],
            [40, "d31e968f112538e7e77c"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_70426825": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_dc6cae4bf7e2091688fb",
        [
            [0, "c19b86c2b96cd2bb6ebd"],
            [17, "ffb30a415dec3c530dbb"],
            [33, "77738e333278fba57dc9"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_ab8a30f8": [
        "omen-2_rig-4",
        0.1,
        "oar_robocurve_cbf490d73d44cbe900cb",
        [
            [0, "5ec2a8edbeedcde03ada"],
            [13, "bd523d38f77f56fdfe11"],
            [27, "bdfb5b9c399739447bb9"],
            [40, "544faf1e0d7b293faeae"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_fcb18a67": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_ad6c56f925eedd8e6b88",
        [
            [0, "3abe55b4e30d483a34a0"],
            [13, "2f55eda0b88e8b8c2635"],
            [27, "bcb9dc828eed3a85466d"],
            [40, "49bff9770c8777687a60"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_4b852687": [
        "a5_rig-6",
        0.5,
        "oar_robocurve_d2b715c4d7763d3e1941",
        [
            [0, "7bdffee529ad9b3fb25d"],
            [20, "1afc8bde59e15602b7ed"],
            [40, "2341ed94b4df76af1f43"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_0b0eb1b4": [
        "a5_rig-4",
        0.83,
        "oar_robocurve_f24b9d8224941e237d40",
        [
            [0, "b13a6f0476ebd1db6ce8"],
            [20, "f28e68f08d8010624407"],
            [39, "d73d4e3b785b37484798"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_8660e5e0": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_4a0d2341fbffa8ab210c",
        [
            [0, "c91242ebbdd1bb86d8d5"],
            [9, "65533b57f4f2566496fb"],
            [19, "90e7e419e839377ca516"],
            [28, "f8776deb18f47df5dd06"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_485539b5": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_0f79554083f28a794c22",
        [[0, "f29f7b30d9ec5335010c"], [30, "c763d5ee93b77ff448ad"]],
    ],
    "datacenterbench-omen-2_rig-5_adhoc_ddba9cb4": [
        "omen-2_rig-5",
        0.5,
        "oar_robocurve_b6e8a1b07f319190ec1e",
        [
            [0, "27a12904d8b043e1a13c"],
            [20, "e674e7ef9e509cf4f81c"],
            [39, "5cd264ef7dc7ade8bafe"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_a814cf62": [
        "omen-2_rig-4",
        0.75,
        "oar_robocurve_4c5bebcc3e5aad80043c",
        [
            [0, "f51e32b787cf568f99f5"],
            [13, "c29df39f390ae968dd10"],
            [26, "8eba48b87217558bfd70"],
            [39, "bfceff92aaedadd83c47"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_c182b30f": [
        "a5_rig-5",
        0.5,
        "oar_robocurve_c70987360d2199b0a0db",
        [
            [0, "7163b693e094e76adac4"],
            [18, "5326b84cf0b4c1c31003"],
            [36, "2431a55caaa27b816e7e"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_87ef4fc0": [
        "omen-2_rig-5",
        0.1,
        "oar_robocurve_15a428b5a7e458f289fe",
        [
            [0, "0355753302735eae9866"],
            [8, "8d8a1f677a0ab70db3a4"],
            [17, "119228bfb085e060a28c"],
            [25, "3be0e8dfd5d2fbc3e4ec"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_6ff83667": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_3508fe735986de8dcf34",
        [
            [0, "16d6cc70a54c1d69a46b"],
            [9, "06ddbb920027c1630dfc"],
            [19, "ad1e3c44f8f514fbfd2a"],
            [28, "e87a5ae5488f7486f661"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_1cf6e333": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_be1465feb7b17c819cbc",
        [[0, "dcd9f5dbe3f6747f2b36"], [34, "50021fcc7636161712c5"]],
    ],
    "robodojo-a5_rig-1_adhoc_3d7d02e0": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_d75631b0034785208c34",
        [
            [0, "5889ad9f0672c5527ebf"],
            [20, "a307d19753e0fe93d179"],
            [39, "eb59a1a23b35276f8058"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_4ab83ae2": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_a7af248130157afd1221",
        [
            [0, "c276eff6426256aac682"],
            [19, "3371c62fe124bd32fd6d"],
            [37, "72ef0e1d33e3473f5502"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_df069a40": [
        "a5_rig-5",
        0.5,
        "oar_robocurve_7e31febf56e28a35327f",
        [
            [0, "2d0e39702b73987f8176"],
            [13, "1fd9449601bab502d2ca"],
            [26, "5d75fd4ab2e710aa8735"],
            [39, "458f0126928d6df4556a"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_dd679382": [
        "a5_rig-2",
        0.5,
        "oar_robocurve_6f701c0d60eff65dfd04",
        [
            [0, "30b8bea2764d0cab6ff3"],
            [12, "fe922e097e3e5be0f791"],
            [24, "c381e1a822394080c71c"],
            [36, "bc0fb066a1ffda813db5"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_4bf1dcad": [
        "a5_rig-5",
        0.75,
        "oar_robocurve_8af28df5bfc4e6fb280d",
        [
            [0, "d66922e0429d6a439697"],
            [18, "263020625ffa335f0fab"],
            [36, "d8f43b0df558098f9ec4"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_801ac8c9": [
        "omen_rig-2",
        0.1,
        "oar_robocurve_667dfc0a57688631907b",
        [
            [0, "08348251bab25d8cce97"],
            [11, "bfa45f8aa7f3683f3bdb"],
            [22, "37edd0477cb2cea81270"],
            [32, "d8140cead35d136fb7df"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_bf37d0df": [
        "omen_rig-1",
        0.3,
        "oar_robocurve_aed0c020a8b2aabedd4a",
        [[0, "3e0c274d8d089d123293"], [30, "913bed0dada028431901"]],
    ],
    "robodojo-a5_rig-1_adhoc_359542b7": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_b23491b7c0ab38aaa650",
        [
            [0, "ba1a46bff98a4ace97d4"],
            [16, "93b84c7d638eb7200e73"],
            [31, "01f21bcfd0c7c6dcd8b5"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_5d50576f": [
        "omen-2_rig-5",
        0.2,
        "oar_robocurve_601fa020d1c6934f7c44",
        [
            [0, "4bcf761883b80818777d"],
            [6, "e965ccf5a68192033b28"],
            [12, "281197264c0b6636a7ab"],
            [17, "ad2a4e72c167edd8844e"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_9a228bbf": [
        "omen-2_rig-1",
        0.3,
        "oar_robocurve_8237b90db48bbbc8f234",
        [[0, "15175bdce1053993b9a3"], [39, "7e1c8cac0c3fe9df7577"]],
    ],
    "robodojo-a5_rig-4_adhoc_4371cd2e": [
        "a5_rig-4",
        0.67,
        "oar_robocurve_ac540b9123696106f970",
        [
            [0, "6fbdad8151f6f94a7598"],
            [20, "0ccb4282e48688b7f0df"],
            [40, "be84348672d0e1603a6d"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_01fb0153": [
        "omen-2_rig-5",
        0.75,
        "oar_robocurve_ff0ffef169aa7261de95",
        [
            [0, "55383c99d44166b0a88d"],
            [13, "a1f89d2401f5777e37f3"],
            [26, "a486b5ee6ff3733a29fe"],
            [38, "e9079e84b980db08e4da"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_6aaaee5b": [
        "omen_rig-2",
        0.2,
        "oar_robocurve_f0a163fa67f7611f4c6c",
        [
            [0, "090707aaff55088a49ab"],
            [13, "9abf017c1622eddba61e"],
            [26, "38b63d0177dc457c69e9"],
            [39, "c853e6d96a3f2a221102"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_dbbc187e": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_4d6a6867c24a42bc39cf",
        [
            [0, "6c53abab537a91f71f9c"],
            [13, "d5f42bb535eea39ff9a9"],
            [26, "c9f49cbe42e77edbf767"],
            [38, "646d0f095191574471d8"],
        ],
    ],
    "datacenterbench-omen_rig-1_adhoc_4777b885": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_1af18ec0c590b4481eae",
        [
            [0, "f9e5989d3e6aae5004fc"],
            [9, "a937d0795cb6632165e8"],
            [17, "cf5c75be3ac5cdf862ce"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_f5e1eafc": [
        "omen-2_rig-3",
        0.5,
        "oar_robocurve_1d657152dd0837c164e8",
        [
            [0, "de38ce02c23203efb9fc"],
            [13, "56b96f233febada1196f"],
            [27, "4e1bdf9c7608d1c1c4c2"],
            [40, "41b6800393e51d5e3e88"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_12b2a64b": [
        "omen_rig-6",
        0.5,
        "oar_robocurve_84ed3b3b21de0d57fae3",
        [[0, "37d8d6d143bd374a8c8d"], [37, "434bdfcb9c7f907e1c08"]],
    ],
    "robodojo-omen_rig-2_adhoc_f17cfa1e": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_6400201708455912b7e2",
        [[0, "7c3f7aae6703a98fbba5"], [36, "b3a0746131df404237b6"]],
    ],
    "robodojo-a5_rig-6_adhoc_e90a4377": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_7720a9dffdf856584274",
        [
            [0, "3aff7152660bcbcc9d71"],
            [13, "3e406203ade6bdc7d223"],
            [26, "90e82dc99e786974a49a"],
            [38, "6ac75f4263eef74731c1"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_67c5acfb": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_3c9a8d78315134f4e4b5",
        [
            [0, "24b581c575f9d356d0f2"],
            [6, "feb4daa88fd5d8a83a75"],
            [12, "43e26d38b4b89296447f"],
            [17, "d2a926457a232c73cefe"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_b370ce94": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_83a59fb37bed0b1bf6a4",
        [
            [0, "0ab465a468f2a6a227f5"],
            [12, "fb26cd2d3aaef5d11ee1"],
            [24, "90af6c365a754370c67e"],
            [36, "4b93c79b8a41cf824c9a"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_da4a0973": [
        "omen_rig-6",
        0.83,
        "oar_robocurve_6e5c5408b5c09e62c7fd",
        [[0, "f06e18c8cbecfa5e8547"], [39, "217730aa036a398a3987"]],
    ],
    "robodojo-a5_rig-2_adhoc_9faf7e15": [
        "a5_rig-2",
        0.75,
        "oar_robocurve_80855195c3383d849525",
        [
            [0, "6975579afe2d156427d2"],
            [13, "d19cdb5f39bc5b40b106"],
            [26, "cf081260966036407399"],
            [39, "5dd96aef08f9c77f07ad"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_7cbd0b01": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_f14a58060672cdd8ce67",
        [[0, "d6f732e6be0ad484a3cd"], [39, "af25b4d5aee52e0db374"]],
    ],
    "robodojo-omen_rig-6_adhoc_5cb8cc2d": [
        "omen_rig-6",
        0.5,
        "oar_robocurve_07801bea8aca110b8195",
        [[0, "af55e3189a889cb336b5"], [39, "97c7cabd148c404500fb"]],
    ],
    "robodojo-omen_rig-6_adhoc_33bb04e4": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_d33fa52f4fafbaadde02",
        [
            [0, "fd9323928d39fe3c03ef"],
            [12, "3ce77da1a860c6b01df0"],
            [25, "735448c8a08d8ef58546"],
            [37, "5ec5a3a1d5bc56a276c0"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_4a79b896": [
        "a5_rig-2",
        0.2,
        "oar_robocurve_2ff978070ea94d7f0b9e",
        [
            [0, "2d6c2d81f52b1f2ca5fe"],
            [12, "7bb5512dc62ad37a53fc"],
            [24, "a399d51c355894540740"],
            [35, "e79cc122a456f3d86fed"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_8f2e9f29": [
        "a5_rig-2",
        0.5,
        "oar_robocurve_08835b92f9581a6a58cc",
        [
            [0, "709cd89ad7c594271b88"],
            [10, "c21b4940d81b565ba728"],
            [20, "b83c203b9391b3eb731f"],
            [29, "b55686fee04829f4dc1a"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_d3de0b5d": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_5ba783b8e965f5a45ebd",
        [[0, "93832a502335669e9e9e"], [39, "35cf676ca2545867a353"]],
    ],
    "robodojo-omen-2_rig-4_adhoc_a52863b5": [
        "omen-2_rig-4",
        0.75,
        "oar_robocurve_8ed96b81100ca3b16836",
        [
            [0, "8ba9a3676dddc5504931"],
            [12, "b7290644bc2df565b655"],
            [24, "81d18b45528d815f74eb"],
            [35, "fb1feb9d53b6633f0333"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_f6851088": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_9dfa3bbd6d38464132f7",
        [[0, "b8faf1731d23147fdb6a"], [40, "f2b374fb0f3c09e507d9"]],
    ],
    "robodojo-a5_rig-6_adhoc_53705a8d": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_e0e4e903b7afe1389c12",
        [
            [0, "4878d7fef8dbc51a37a8"],
            [10, "399646d178073b4f945c"],
            [21, "aadb057a81413d6fb27a"],
            [31, "8214306907b87976279e"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_537da573": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_7d6fb0c2f15b7cb74957",
        [
            [0, "14a06fb8a087edd109a6"],
            [18, "d6d43908611b135c9469"],
            [36, "d8c596ee1d802ccd7f37"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_20b54d19": [
        "a5_rig-2",
        0.2,
        "oar_robocurve_6b100786f9f73828b99c",
        [
            [0, "7246e633e1697a210b88"],
            [11, "92eac1b501debf75b111"],
            [22, "3c6e4225a22dc88ec36c"],
            [32, "1e03eae568cb75976ba2"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_08b50c22": [
        "omen-2_rig-5",
        0.75,
        "oar_robocurve_558c2906cb0dc9a6b3ff",
        [
            [0, "f27fefd7096bbb59092c"],
            [13, "bfd5588bee557c00d7cf"],
            [26, "4f03abff69c5985d72a2"],
            [39, "80d960c1b2ed82bd1a48"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_d438219f": [
        "omen-2_rig-4",
        0.75,
        "oar_robocurve_46869d751a881364390c",
        [
            [0, "64919c52f9c31f58c40f"],
            [7, "42016ea045a914846c54"],
            [14, "f9cb85e8cdffb7e7c09e"],
            [20, "d37d93d4ecc7816c5e70"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_698d4c66": [
        "a5_rig-1",
        0.8,
        "oar_robocurve_14c6fd2333b5ecea7865",
        [
            [0, "d216cd2f84004985ca30"],
            [19, "010a836a2bc506a9d015"],
            [37, "9bd795fd51f6562db0fc"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_6a430c0e": [
        "omen-2_rig-4",
        0.1,
        "oar_robocurve_8c03dd49764349e7952b",
        [
            [0, "f080a262a2e810a8cdd0"],
            [13, "f2c905daa19f992bdb6a"],
            [27, "1c9ef3a533a59750c02d"],
            [40, "a03c68766272891c1f51"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_fd9894e0": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_bfe17bf644c7b4553e93",
        [
            [0, "98269b9b6e2b86a72546"],
            [11, "9b191b6a20bebbb4e1a8"],
            [22, "bcb8bccbbb8eb0511e44"],
            [33, "73a4eda5163a27bdcdb7"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_37ff2e6c": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_7ee7db0875aa95bd441b",
        [[0, "8852db32762be4157c1d"], [39, "04add16cc41875b3790c"]],
    ],
    "robodojo-omen-2_rig-3_adhoc_2b830f2e": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_4ef5fd7cb23a6946ce60",
        [[0, "6ae739931c924fae3c52"], [40, "86dc6924c91e2beb3a1e"]],
    ],
    "robodojo-omen-2_rig-5_adhoc_b45a20a4": [
        "omen-2_rig-5",
        0.1,
        "oar_robocurve_0440dbc9eee9ccc9f433",
        [
            [0, "83585bd16a53cf920472"],
            [5, "3d991c1a489dc6d5743c"],
            [11, "a9b2452bbde6d79bdb3e"],
            [16, "eeac1ba03fbe826e42fe"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_8ba2247d": [
        "a5_rig-5",
        0.75,
        "oar_robocurve_8b31aa76c176f503cf9f",
        [
            [0, "c2b813fa9d95333c8046"],
            [13, "34e3d106024066e228aa"],
            [26, "4dabf778509cb876b986"],
            [39, "55281aec0f6c06dc205a"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_8a06ca33": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_3eb1af583532740dc05b",
        [
            [0, "d6c6ed1efc3e42dd6b32"],
            [13, "76e7865077f8ed9e0c17"],
            [26, "81f34c8d9d5e7acff8f8"],
            [39, "d9daa0b33d7579b6d8d1"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_7d7ee487": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_c93de1f39d386bd53d15",
        [[0, "e653f6cf19aba778b1cd"], [40, "61569fb5865d7636e5e3"]],
    ],
    "robodojo-omen_rig-2_adhoc_32aa1cbd": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_0816f0e8ee9026b1c53d",
        [[0, "e7beaef337d42e16990b"], [38, "f2fd1f78570831ccc87c"]],
    ],
    "robodojo-omen_rig-1_adhoc_c89e9e50": [
        "omen_rig-1",
        0.75,
        "oar_robocurve_6158733077d45d1eb2cf",
        [
            [0, "b60e4d9baac686549000"],
            [13, "d8cae83662f3c1f61104"],
            [26, "5ca28c1bd126b167807d"],
            [39, "67a33747538453a069e6"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_50ff2354": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_8ed4ce7b2b10cf026b43",
        [
            [0, "99d173449193428f4c31"],
            [19, "e57e785e77e320e36e29"],
            [37, "35b445997ca3bf05c039"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_2f898da5": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_ad9de89c361280391284",
        [[0, "13c4c804cd075cbbca2f"], [40, "168bc380ce37819256df"]],
    ],
    "robodojo-a5_rig-4_adhoc_0ab0d6ed": [
        "a5_rig-4",
        0.83,
        "oar_robocurve_ef9d2c632e38440ee2e3",
        [
            [0, "80b1f2c7e13921158b96"],
            [20, "a3aecc8ac33b59f579ca"],
            [39, "f7b23ae6cf4de50213af"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_7fb0e624": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_afd7397e3d97345c41b2",
        [
            [0, "6512ec38bef994cb960e"],
            [9, "be9725e27243328a39fb"],
            [18, "48977323b9b02dd4a591"],
            [27, "b0bfc81e6e3b83b3c3c4"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_edc822cb": [
        "omen-2_rig-5",
        0.1,
        "oar_robocurve_ab0fb762a3921770cbcc",
        [
            [0, "f4f327c06bb3fc1dbbec"],
            [4, "ff9472764c66a48936b0"],
            [9, "149e4488ec9f19638acc"],
            [13, "96e73fc8ad7f482fdbdb"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_0e86fe0e": [
        "omen-2_rig-5",
        0.5,
        "oar_robocurve_30ddc7d8973c0df18e43",
        [
            [0, "8b6d6fab2e3e67e7dfbb"],
            [11, "fa50c39476ae389b4ebd"],
            [23, "210bf70f875662d2b523"],
            [34, "18e2265086246f94d695"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_2f92eb67": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_e3411980d741f58819d1",
        [
            [0, "09d7c1772de0c2697c02"],
            [12, "088995c98b7bc5d4d3b8"],
            [25, "29dab5fd37cb974bba0a"],
            [37, "19dbbb084351905f10b1"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_2149a836": [
        "omen-2_rig-5",
        0.75,
        "oar_robocurve_e1460fcbeea6c959737d",
        [
            [0, "242b5d1d92d2d1474822"],
            [10, "26fac01abe43c2aa29a1"],
            [20, "e66f46abfdd5ba65de84"],
            [30, "db400e7817c19e81de4a"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_16bb9be6": [
        "omen_rig-6",
        0.83,
        "oar_robocurve_9683ae3c0adee2afcf36",
        [[0, "ab2bbadd19256d8c292e"], [39, "af2a18f701c123cb66c5"]],
    ],
    "robodojo-a5_rig-1_adhoc_f0da0ca3": [
        "a5_rig-1",
        0.5,
        "oar_robocurve_7ed50d6cd30303ee8b45",
        [
            [0, "b44a281a462d600cb3a0"],
            [19, "40c6cc49b1cf1c0ce372"],
            [38, "534d6fec3422eedd6eb3"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_931da248": [
        "a5_rig-4",
        0.5,
        "oar_robocurve_68193470f733d446c046",
        [
            [0, "7a60338bcb4bf84ba308"],
            [20, "c304862d5a18e38eeda2"],
            [39, "f6934372f2b04eea5783"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_a68a5402": [
        "a5_rig-4",
        0.83,
        "oar_robocurve_d872780477fe8fae72c8",
        [
            [0, "4a0e6994659308e64526"],
            [20, "03507cbff5707e65dde7"],
            [40, "9e3b9ffceb83b367aa43"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_6bb8625e": [
        "a5_rig-5",
        0.75,
        "oar_robocurve_89bd7372fa7fba7306ea",
        [
            [0, "7cab7fe3c66f2249e91e"],
            [13, "fc9e5ec7b5e6721201a4"],
            [27, "f2bc452bb2b7b503b3bd"],
            [40, "92817365fabb287cd9eb"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_39629402": [
        "omen-2_rig-5",
        0.1,
        "oar_robocurve_e30161c6e847071f4cd4",
        [
            [0, "9efd75dd1e22465a893c"],
            [8, "d9c2eec86ce4a6d9102c"],
            [16, "c29a7318bc03285bb57e"],
            [24, "f6a6efe0985bb4f293f9"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_ed4aa602": [
        "a5_rig-5",
        0.2,
        "oar_robocurve_8ff7f3f1cacce19df015",
        [
            [0, "5f25e72c830c62eae1f2"],
            [11, "30c386f5a902edcd8a8d"],
            [22, "cd671819fdd299ef1e68"],
            [33, "71da934c17fe9bf55753"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_0ad9f05e": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_6f426882506846ee72c4",
        [[0, "dda17ff39c543ae1c608"], [39, "5d41daf671814dea94c6"]],
    ],
    "robodojo-a5_rig-1_adhoc_83a23865": [
        "a5_rig-1",
        0.5,
        "oar_robocurve_4c5c882ddf15d0ed2bd5",
        [
            [0, "c8f48259d74b079292da"],
            [20, "14b208c6bdc406db7e9b"],
            [40, "42d7484771bcbbe0ea90"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_88d84afa": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_7963f0c43f5b0a588101",
        [[0, "9246d396092d5b32fc7a"], [38, "631d8ce68c7650f505a5"]],
    ],
    "robodojo-omen_rig-6_adhoc_4cac17a4": [
        "omen_rig-6",
        0.2,
        "oar_robocurve_9c23c824daa6d6bbed67",
        [
            [0, "fec2dfdeb782af301df7"],
            [13, "2a9c3f4eeac09eb8203e"],
            [26, "3f866a1e9012a6e7aad5"],
            [39, "18d3140201a68303e2f5"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_3869b509": [
        "omen_rig-1",
        0.8,
        "oar_robocurve_b3ba6cb6194ec2132bdb",
        [[0, "b139698a89656dda7fdc"], [34, "1c6c51f08939ea7af56f"]],
    ],
    "robodojo-a5_rig-1_adhoc_2b6e271e": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_730eeadc6d2b879ae229",
        [
            [0, "60e36292f28842577f3d"],
            [19, "7bdbcf341c5c9881b0fc"],
            [38, "a9f2df3d44438fd054d3"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_eaaa7c5d": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_4a1182dd65d5a7fa8faa",
        [[0, "60f6e6544e46188f658b"], [39, "0382b3ba528f4814011b"]],
    ],
    "robodojo-omen-2_rig-5_adhoc_b53b12e6": [
        "omen-2_rig-5",
        0.75,
        "oar_robocurve_d84702ae2fda49b6d2f7",
        [
            [0, "6771a08d24f76377360f"],
            [13, "566cf6979526375f163a"],
            [26, "65e6322e8e8173b345d3"],
            [39, "c66f4961f5fa2d16f0df"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_b67959fe": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_b848916f37ac9c0592cf",
        [[0, "186a3cb46d1997c654d0"], [39, "136e2e61c2527920b195"]],
    ],
    "robodojo-a5_rig-6_adhoc_2a1a807f": [
        "a5_rig-6",
        0.83,
        "oar_robocurve_53278d721c11b98dcb35",
        [
            [0, "3412d8c68a0ba9fd1d89"],
            [20, "b5ff5d6a4491db38f114"],
            [39, "d0ea9e97319fb2bee3b1"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_fbc3db12": [
        "a5_rig-1",
        0.25,
        "oar_robocurve_d470ed7cb21caf59fd52",
        [
            [0, "9bdacfb5329feb9af237"],
            [13, "017595b7359d9c0eff22"],
            [26, "4d23df21ff4ea443e529"],
            [38, "865c8fabe6a0781d8cd4"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_d7122a99": [
        "a5_rig-4",
        0.5,
        "oar_robocurve_3642e0a98179a4c6ee3c",
        [
            [0, "b275b6c23a9dab905cb5"],
            [20, "6152c16cfd98fbb14deb"],
            [40, "6d3da652591978a3ffaa"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_e13752f5": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_3eca76d985c8d849676a",
        [
            [0, "f810827f6d2e1032389e"],
            [20, "bc92090c611a7aab475e"],
            [39, "ab3c24abbace9fd81935"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_01223e98": [
        "a5_rig-6",
        0.83,
        "oar_robocurve_e043fdea2c5448b06613",
        [
            [0, "810d734b220b1237f5ba"],
            [20, "4b6c82c7797c3f466f53"],
            [40, "7cb647a2ef171d1c29df"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_2c19a832": [
        "omen_rig-1",
        0.1,
        "oar_robocurve_b7dd73fdf3a962b83a16",
        [
            [0, "cefbf0fbc06ab0d462c6"],
            [13, "2f9dec072601164f926c"],
            [27, "7c242bc8acf30f8a7bb7"],
            [40, "08ee10bc2c6667c5a4db"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_571202bf": [
        "omen-2_rig-1",
        0.75,
        "oar_robocurve_a7a7b2894223da493d2f",
        [
            [0, "aa80f49864b8ac780e4b"],
            [13, "aac05439b4ae007388d8"],
            [26, "9d000dace391b5fb987a"],
            [39, "41945fb531b8fbd94620"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_fe08f93a": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_222b2cefc94e95e48ca9",
        [[0, "e310492e966360a92e7f"], [39, "7da465289f308e9b2dc6"]],
    ],
    "robodojo-omen-2_rig-1_adhoc_2149b543": [
        "omen-2_rig-1",
        0.9,
        "oar_robocurve_2774503d06327cb6daa7",
        [[0, "2f7ebb2d35e500ad736b"], [38, "449e91ce0e4da6cea586"]],
    ],
    "robodojo-omen-2_rig-3_adhoc_490b7dd2": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_971cdbfc7eae30ee6586",
        [[0, "236f5caedada276de0ed"], [39, "cc056f6ee2843795b939"]],
    ],
    "robodojo-omen_rig-6_adhoc_23d6429d": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_3140f920c80273ac9299",
        [
            [0, "efe7ca001f5e68c3c2df"],
            [13, "2c6633502e6e0cc3e32d"],
            [26, "181ef4e2d9716d7560e9"],
            [39, "08baddda90bcc96f78e2"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_636e548a": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_82c930fea87556969718",
        [
            [0, "3a8b2780f8f1afca2db2"],
            [9, "837dc0883d7594472771"],
            [19, "9455edfe66f98e6848a0"],
            [28, "742669fa1cc458137d9a"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_036af9e8": [
        "omen_rig-1",
        0.1,
        "oar_robocurve_7ea0aedf1e332860efc3",
        [
            [0, "12783b937129dd30558f"],
            [11, "f18114662e108b2a7481"],
            [23, "3790da311a1d3e08e05c"],
            [34, "959203b7d422eb5dcd58"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_4a5b12e8": [
        "a5_rig-2",
        0.2,
        "oar_robocurve_e14fa2b22f7da31acb6d",
        [
            [0, "d4d82333e52ff476aeac"],
            [8, "5fd67900e11d5cf82225"],
            [17, "37082a2e131ef597f83e"],
            [25, "2d3bf42786376b32546f"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_8e22f16f": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_d3b283495dc3bfa09095",
        [[0, "5e8e532f18172e320ec9"], [32, "b2bfdd232acdc219698e"]],
    ],
    "robodojo-a5_rig-4_adhoc_79781722": [
        "a5_rig-4",
        0.83,
        "oar_robocurve_7f4620884aeb9d2fa672",
        [
            [0, "6da2f42f7cbf1626deb8"],
            [20, "aefa3b3d791a8e061256"],
            [39, "55f1fa03743bba468b7e"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_df033ca4": [
        "omen-2_rig-5",
        0.4,
        "oar_robocurve_f6dd00c7d4be21f42901",
        [
            [0, "7bf1aafb12a3d6e89796"],
            [13, "55d4deb526ad521b0c31"],
            [26, "34025b9410bfebd1dd9a"],
            [38, "40be912894a8ba626c1b"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_36ebab2c": [
        "omen-2_rig-5",
        0.1,
        "oar_robocurve_d0a0def235b5e81efd86",
        [
            [0, "b6da06e4ad4e63e7f552"],
            [6, "c07445750797f0689f87"],
            [13, "349e33f662fcbdef8e37"],
            [19, "4f461abeaa224556cb64"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_922137b1": [
        "omen_rig-6",
        0.83,
        "oar_robocurve_0f2f62cd841991bc726f",
        [[0, "8a1b91c522f3154e8346"], [40, "9deb2d0a3e2728916ce7"]],
    ],
    "robodojo-omen_rig-2_adhoc_b9eac4d6": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_e29ff29210f2164f33ef",
        [[0, "743820d4b3f2a9be80ba"], [31, "def0854ba5d6610c1ac7"]],
    ],
    "robodojo-omen_rig-2_adhoc_a4a9f0e4": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_541cda3481dbcbf87142",
        [[0, "ad56beb962144efb6016"], [31, "4a16ff34632088f62d77"]],
    ],
    "robodojo-omen-2_rig-1_adhoc_3f4bf34d": [
        "omen-2_rig-1",
        0.3,
        "oar_robocurve_ae13844b39ee310beae7",
        [
            [0, "daab2ebaeed03f456c27"],
            [20, "7b7c6097c134d0b1749b"],
            [39, "ebe0dcaeaed408b235f1"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_41375170": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_09e6df4af7ac0803226b",
        [[0, "e344fa241274c89ee354"], [39, "d7041d185994b35b2a14"]],
    ],
    "robodojo-omen-2_rig-3_adhoc_b8e64503": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_2c7b73db6559f91ae74a",
        [[0, "8bb9ba620babf085d513"], [40, "888a609b880d179254c5"]],
    ],
    "robodojo-omen_rig-1_adhoc_170ebfbc": [
        "omen_rig-1",
        0.1,
        "oar_robocurve_be4ce6364e3bd6d439e2",
        [
            [0, "45c50e5a6613544f4449"],
            [10, "8acb47ce9031052a8a33"],
            [20, "9a4682bbdcfab5535618"],
            [29, "72c8f21306832603d614"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_6f13b831": [
        "a5_rig-2",
        0.2,
        "oar_robocurve_7fa87ce193ae4b57dab8",
        [
            [0, "5b33fcf9ef8ed9b29e07"],
            [10, "7c263a85f625b88408e6"],
            [20, "b417e145aec5e0045ec1"],
            [30, "3a2c3052e764a3db07b6"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_e88b031f": [
        "omen_rig-2",
        0.1,
        "oar_robocurve_8eedcc8e8d4f9d098514",
        [
            [0, "279ba84d0be640d8689a"],
            [13, "daab8f64c2891fc0c0c2"],
            [27, "902c9f27d2ec92afafca"],
            [40, "7e35fce22cc2553815fd"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_5c08a8e1": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_2a4f97c0f19af3cddc21",
        [
            [0, "35de2ce71bb9b46f9cf3"],
            [20, "afd16c903c0ad350ac5e"],
            [39, "c46c684fdab4fad4238e"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_870b8cea": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_daa749826c05b288261c",
        [[0, "45366f5b283504457246"], [38, "024720337e41649267f5"]],
    ],
    "robodojo-omen-2_rig-1_adhoc_47bed894": [
        "omen-2_rig-1",
        0.8,
        "oar_robocurve_32df394f1a128f818a62",
        [
            [0, "61232ba2e977c0dee7a6"],
            [20, "89a27a41e81f84cdab79"],
            [39, "e9799ba180840fb7724d"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_3adf2919": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_ca4c6602dc0efd9b9fe3",
        [[0, "fca8dae32b6084f2935b"], [40, "6bcf9fc553a5842b6259"]],
    ],
    "robodojo-a5_rig-6_adhoc_0bcd480f": [
        "a5_rig-6",
        0.83,
        "oar_robocurve_c3bf4acf8253f1f0ef06",
        [
            [0, "d58cfcb99d8b71a7f85d"],
            [19, "527c4c0c1e61e8736b08"],
            [37, "2128553b9298ff863b36"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_38fa582d": [
        "omen-2_rig-4",
        0.1,
        "oar_robocurve_d1250fd3a2d4b70bbbb5",
        [
            [0, "552dfe40967cfc69d7f7"],
            [13, "16674716d35761800374"],
            [27, "4315fe045e0095541eb8"],
            [40, "218824352a023ec449a1"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_efc12e48": [
        "a5_rig-1",
        0.25,
        "oar_robocurve_2e69c940fd0b1b6a2931",
        [
            [0, "c59f42ea6aa860385e4f"],
            [13, "99d3e964e5316ff1efe3"],
            [27, "05e422f77851cb1dfb6f"],
            [40, "d5709eea0864a82eb5cb"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_46d9522f": [
        "omen-2_rig-3",
        0.5,
        "oar_robocurve_1248b3fd831ec183785b",
        [[0, "0841cb1ee1567c7142ac"], [34, "9f139936c66d266045a5"]],
    ],
    "robodojo-omen-2_rig-4_adhoc_e4716594": [
        "omen-2_rig-4",
        0.75,
        "oar_robocurve_cb6107408663f3936984",
        [
            [0, "af0047d79aa37f4da638"],
            [13, "44309530a732e5d26e1b"],
            [27, "a1de5ed73b27546c0223"],
            [40, "8f9c3a98f5790b2ed44c"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_a355503a": [
        "a5_rig-1",
        0.5,
        "oar_robocurve_58629c58f7bbab95de13",
        [
            [0, "ab9279ff4e14a728a74e"],
            [17, "36fbd678c254cd106484"],
            [34, "e4583292336d4fe9e1a1"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_19de700a": [
        "omen_rig-1",
        0.3,
        "oar_robocurve_bdc432d549b31c393094",
        [[0, "cd303229ee56e0880aac"], [28, "75bc9a9aebf0d2888c95"]],
    ],
    "robodojo-a5_rig-4_adhoc_677ad0c9": [
        "a5_rig-4",
        0.83,
        "oar_robocurve_313e4d75722cdfb0e2f7",
        [
            [0, "01f30015058c325ff982"],
            [20, "328f1999a0744a3ac765"],
            [40, "162238bf44889dcf6376"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_9ae5d281": [
        "omen_rig-6",
        0.5,
        "oar_robocurve_41129dbf4ff6b9fde561",
        [[0, "04c315639e440e23310f"], [39, "a4409d7f0440311f7432"]],
    ],
    "robodojo-a5_rig-6_adhoc_3d93520f": [
        "a5_rig-6",
        0.83,
        "oar_robocurve_65e379335d1ab4991c07",
        [
            [0, "e012d926f28f6a651543"],
            [13, "0a2f28260fdb3f8a868b"],
            [25, "cd8fa9d37d9b2ede2849"],
        ],
    ],
    "robodojo-omen-2_rig-2_adhoc_d03ab532": [
        "omen-2_rig-2",
        0.25,
        "oar_robocurve_ed06fe3dc17fb677fed0",
        [
            [0, "ec6f1e4a5267c1659431"],
            [12, "d1f685cbe8e4239e1727"],
            [25, "a0d7630f7e19ad014581"],
            [37, "c8b09a3c6c15a8d92335"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_370cd289": [
        "a5_rig-4",
        0.83,
        "oar_robocurve_331ee6b16e99f8e142e4",
        [
            [0, "66fef1b370c622ba19fb"],
            [20, "425c48f6f9ad27dab362"],
            [39, "bd8872efa0d4fd19413b"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_2d7e12ce": [
        "a5_rig-2",
        0.75,
        "oar_robocurve_61a3c60a468876b4a110",
        [
            [0, "ba49f32ff3e1ffd1fbc9"],
            [12, "4d3cccd6ac4b2ce5372a"],
            [24, "29d6a2b46f9ab6727256"],
            [36, "cc31eae9ec7224026809"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_4c0e69fe": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_c45d0985e8cc6aa87621",
        [
            [0, "80130b57599244e8aa0f"],
            [13, "e71daaa9f78dd9bd1c36"],
            [26, "b403af4ca8f2ecaef129"],
            [39, "8b7806e951aecbde5a9e"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_832d0c0f": [
        "omen-2_rig-5",
        0.2,
        "oar_robocurve_3279b1b3fd999b07df33",
        [
            [0, "4aa5fdbc3aac7fcbfc1f"],
            [12, "8e0dec37c0ad47357a98"],
            [25, "9aebdfff989f12408b5d"],
            [37, "76c74cf06f846771f5fd"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_89023136": [
        "a5_rig-6",
        0.55,
        "oar_robocurve_d3e326d1dd47cd8e3776",
        [
            [0, "1b1a1662b74af1b83104"],
            [13, "a0abae3f2388210b44f4"],
            [27, "4b185efbeda2d562ce32"],
            [40, "021549bce260e0c29f33"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_e4e62741": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_7e94b606e90ed6949d73",
        [
            [0, "1389ad6c1a9ed6dec22f"],
            [10, "9b20c63559e73eb4ea37"],
            [20, "7ba5e8beec0593f806cb"],
            [30, "ba5c8ba6726f081684af"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_a0b4d2bc": [
        "omen-2_rig-5",
        0.2,
        "oar_robocurve_fb6ca82c2f09045a22f1",
        [
            [0, "4cf74814bfc58bf0390b"],
            [9, "b0eb441c16c96e01f3a8"],
            [19, "71003fca7b0f1d0e2323"],
            [28, "ddd66357715ba2c9f3f2"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_46ccb6cc": [
        "omen-2_rig-1",
        0.5,
        "oar_robocurve_de6374caaf0a2082a8b0",
        [[0, "6a8659a11612b1c4c195"], [38, "16654cada575af75ffd5"]],
    ],
    "robodojo-a5_rig-2_adhoc_2c6b259f": [
        "a5_rig-2",
        0.2,
        "oar_robocurve_ce8a105c77b6f0367a4a",
        [
            [0, "4c97d1449ab4f4c3d7fd"],
            [10, "dd77b87f2a73db2d85e0"],
            [21, "c6fce811788d7cd36ab5"],
            [31, "5407f81a4ed9d9ec9d55"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_df5daeca": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_855bcfeb1d953d16c722",
        [[0, "e1f59a61db754fa963a7"], [40, "93ba3af55c4c0870b2ee"]],
    ],
    "robodojo-omen_rig-6_adhoc_c18d5157": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_07a1d9b457dc6430cd16",
        [
            [0, "9eb961a3cc65bb2139d6"],
            [11, "e45e4b3c366d496c3f9a"],
            [22, "4989b87bb61f0d576da0"],
            [33, "7e67ff98ffb3ac5dbbf9"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_7b62b58d": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_5467adee956c4f06eb57",
        [[0, "8f40a8630c8d98afbf55"], [39, "cae65d4f0e946482e4d0"]],
    ],
    "robodojo-omen_rig-6_adhoc_4c04be32": [
        "omen_rig-6",
        0.5,
        "oar_robocurve_33f3790cdf8c9b759395",
        [[0, "00ca71057d0885896d0b"], [39, "5ca0426a8a1bb2959364"]],
    ],
    "robodojo-omen-2_rig-4_adhoc_de8198f5": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_39b132ed8d227b2661c5",
        [
            [0, "95ee6b4023b73657307d"],
            [13, "3ab20885527feeba22bd"],
            [26, "0693f82fe61c525aa7b4"],
            [38, "372df41d2a77ff53ee60"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_c5d74cfb": [
        "omen-2_rig-1",
        0.9,
        "oar_robocurve_f7512d4415767c8a2eb4",
        [[0, "5729d723623ce9b9bc3f"], [39, "4573c238f4732b4f8322"]],
    ],
    "robodojo-omen_rig-6_adhoc_1ddd5393": [
        "omen_rig-6",
        0.5,
        "oar_robocurve_48587ca6203b317698ac",
        [[0, "9ad9bc6d370a5cceec62"], [36, "50204321bd7f512790e6"]],
    ],
    "robodojo-a5_rig-1_adhoc_b17d77f7": [
        "a5_rig-1",
        0.1,
        "oar_robocurve_ec788b24e91a45ddbd4a",
        [
            [0, "761ca4a224d1a2a57bb2"],
            [12, "d2949c1a2ecdde5decf1"],
            [24, "4755e77542aff19f894b"],
            [36, "43c43609531df82d49bb"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_bc9dce25": [
        "a5_rig-4",
        0.67,
        "oar_robocurve_f5c270c7137b428237da",
        [
            [0, "8c477b97239af68fc4e2"],
            [20, "58f06947e95ed3a584e4"],
            [39, "35440f006e35b72d0e26"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_5adb4328": [
        "omen-2_rig-5",
        0.25,
        "oar_robocurve_49b7ea371ed8ba00d3eb",
        [
            [0, "7d0dcadbcccabca70813"],
            [13, "5de40e691f78ba2aeb39"],
            [26, "2f038e06ee12077c7c55"],
            [38, "9111af69afe2d0d02a63"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_5aa64742": [
        "omen_rig-2",
        0.1,
        "oar_robocurve_8918903f038e922fdbb6",
        [
            [0, "296527852109833494ab"],
            [13, "055687911583bd0d0d2e"],
            [26, "b419214abe052398a554"],
            [39, "b82c3da83cd30c7c8655"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_98092668": [
        "a5_rig-2",
        0.2,
        "oar_robocurve_07d8f4087d996002e020",
        [
            [0, "fc832da90d8f1883ff0f"],
            [11, "8d219214a4e51ee6938b"],
            [22, "033c7010284b86f0a32f"],
            [32, "a9d756bb39488a50c74a"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_396dc673": [
        "a5_rig-5",
        0.5,
        "oar_robocurve_b12f24141c00bc8652a6",
        [
            [0, "93ea79b803b6d12144aa"],
            [12, "0a209afa2985b40f4bc4"],
            [24, "589b9e81bc1b7c082c85"],
            [36, "747097c68099ba60ec2f"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_61ce33d4": [
        "omen-2_rig-5",
        0.5,
        "oar_robocurve_539fa3da520511e1f775",
        [
            [0, "509956bf4708a4ee7147"],
            [7, "a9797daa27c972ff8ef1"],
            [14, "bd9dbff4af608557fb9f"],
            [20, "51c961336fdddde0b03c"],
        ],
    ],
    "robodojo-omen-2_rig-2_adhoc_61febaee": [
        "omen-2_rig-2",
        0.25,
        "oar_robocurve_8ab240113d66995a4335",
        [
            [0, "27b1c018a42bcc15297d"],
            [13, "657ba2e4d47a4e5f88ab"],
            [26, "f3e05f2add2815908bc5"],
            [39, "5540e1b0e896c3e6bbaa"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_ce4c45a8": [
        "omen-2_rig-5",
        0.4,
        "oar_robocurve_3970b1f769275b2a2caa",
        [
            [0, "9883d349efbd3d642d1c"],
            [13, "69027bf3552ae51a2844"],
            [26, "55b6cfcfbbe9e6005354"],
            [39, "782d58bf5f065b35b978"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_9ec8dff4": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_0427d96d8dde965f6be2",
        [
            [0, "d87fb6488118a9a62089"],
            [13, "b901a574dcdaf8eb2dd8"],
            [26, "b188bed893acf77f1bdb"],
            [39, "d91fb52a0325b3a2f213"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_8c497c38": [
        "omen-2_rig-5",
        0.2,
        "oar_robocurve_9b5f15faa4cf8572860b",
        [
            [0, "f4a4f513f2f259552055"],
            [9, "80a1f796c928ca6a47f3"],
            [18, "feb6ca558c8db0dd7fe0"],
            [26, "6685b4773bc110782e39"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_ee7f975c": [
        "a5_rig-2",
        0.2,
        "oar_robocurve_7f78a6ab36a6ebf29a60",
        [
            [0, "26b72588440a0a1a8c5e"],
            [9, "566c269a418e1db6e252"],
            [18, "79eb807b353540727722"],
            [27, "74414ec2b4885b49ab5e"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_45ed6a2c": [
        "a5_rig-6",
        0.4,
        "oar_robocurve_909c5c7316adaf1927bb",
        [
            [0, "855785514b6ba8f74c84"],
            [11, "b9151d155a79db28e188"],
            [23, "ab651c645a1c653bf993"],
            [34, "7ad281eeddca695552db"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_3a5437db": [
        "a5_rig-6",
        0.83,
        "oar_robocurve_c0e67276772ce809bfb3",
        [
            [0, "4da0ada7410611cfb9d9"],
            [19, "de6c449062d54a8c47eb"],
            [38, "906ddcd8f675bdfa6ee6"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_57a530f0": [
        "a5_rig-2",
        0.5,
        "oar_robocurve_a8487a64ab787738ff49",
        [
            [0, "620af83e660f699bfd8e"],
            [13, "49544a73ffcc9ebee036"],
            [26, "bd8789bfefd2b6baf3b1"],
            [38, "e1f00e0116084752d5d1"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_43c42710": [
        "a5_rig-4",
        0.5,
        "oar_robocurve_24685be69966f72f216b",
        [
            [0, "c7adff0abfc454968a9a"],
            [18, "e75e92d98e6baadb95cd"],
            [35, "3f94f1cb8daa6f5ba7fa"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_63822420": [
        "a5_rig-5",
        0.2,
        "oar_robocurve_b080c7ee390d2a1b99f4",
        [
            [0, "276223b26e59a10df010"],
            [13, "deeed233f414852acd26"],
            [26, "5959b988e18f6f8e5283"],
            [38, "7e93338e3734f0245585"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_0d738346": [
        "a5_rig-5",
        0.75,
        "oar_robocurve_e283bd251131d1e71579",
        [
            [0, "78b6d9efe6a878e956cb"],
            [13, "241b32340c9a96904b67"],
            [27, "ca7984bffec4eac47034"],
            [40, "da52fadeee2bc539986f"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_59aaf02e": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_77a1ca9a597d0e5bf798",
        [
            [0, "41f2b3e1d321359f5aaa"],
            [18, "651a41ec81cf074313bc"],
            [35, "cddc066ccd9dfea83274"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_87ca5d65": [
        "a5_rig-5",
        0.5,
        "oar_robocurve_0fef3065807bd8cb2d70",
        [
            [0, "9fb2eb1cb7ea597c08e1"],
            [13, "1e51adf75eab6075566d"],
            [26, "957305a04fa6f99299f3"],
            [38, "f201271a205bcb1361de"],
        ],
    ],
    "robodojo-omen-2_rig-2_adhoc_fabe7d84": [
        "omen-2_rig-2",
        0.7,
        "oar_robocurve_4a9e38a7ee5ca68dbf53",
        [
            [0, "b9b777265619d390b35e"],
            [13, "aea4e720d4e9efe3a2e4"],
            [26, "538b94f9aed7d041403a"],
            [38, "58a9674c9142187c374e"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_01055384": [
        "omen_rig-6",
        0.5,
        "oar_robocurve_0641a4e9595cec7690af",
        [[0, "8ec690bd49a1cf86ba34"], [38, "35cdb28112bb4831430f"]],
    ],
    "robodojo-omen_rig-2_adhoc_bac8dc63": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_95064f35866a16fd4256",
        [
            [0, "baeb028ee874b3a3e18c"],
            [16, "63c12acec5e2a733fbe3"],
            [31, "1a92236078740b5c1d52"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_c144e545": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_e2caad010b3d43e82e4b",
        [
            [0, "38683247d5eeefeead0e"],
            [19, "fb6e4648933864cc953c"],
            [37, "e7285a4ee9b7244db20f"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_e60ab79d": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_65646c308fc8625c4270",
        [
            [0, "ecfab6a53a2755518636"],
            [8, "e3383e0d6ebc26b0f828"],
            [17, "2f865928138705addd5a"],
            [25, "2480b8186b1592dc51ba"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_c687363b": [
        "omen_rig-1",
        0.2,
        "oar_robocurve_eaa16976924bf5d27200",
        [
            [0, "7fd49412efeb3b169d46"],
            [13, "4c6291ecdd7df128eec5"],
            [26, "b5fbf999ebbe89c0ba74"],
            [39, "dda35f6c6079dd8b12c5"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_8104a22e": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_c4e1a2e603734255eeeb",
        [[0, "b8130b08db8f49c0c2e4"], [39, "5591c2545e207c7593d2"]],
    ],
    "robodojo-omen-2_rig-3_adhoc_2490eb28": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_c29bf673bd83bd1a3b07",
        [[0, "c33a30ff17784dcc7a0c"], [39, "dd2846ef30b7b8ba61be"]],
    ],
    "robodojo-omen-2_rig-4_adhoc_9108fccd": [
        "omen-2_rig-4",
        0.1,
        "oar_robocurve_48b1d577129667106fac",
        [
            [0, "40594e941baf88f6de39"],
            [11, "c43f292926dd017c979e"],
            [22, "1618fe6b325c2a39f14d"],
            [33, "7f99a3fb2f728be9b5b7"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_0ae4b392": [
        "omen-2_rig-5",
        0.75,
        "oar_robocurve_0b72c8c7eb82f5dd1960",
        [
            [0, "17ed3299f294e52a8de9"],
            [13, "2c3403e2428b23d04e63"],
            [26, "88fdf20c5f3ad4790735"],
            [39, "f5e1fa40b0377d06c339"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_396c80be": [
        "a5_rig-5",
        0.2,
        "oar_robocurve_2d1ca708c3b6cdeb24cf",
        [
            [0, "2f7025170b3fb4fc1949"],
            [12, "1ebe1f52fb5ae578e4fe"],
            [25, "0aee75ca34d1b2ac0cdc"],
            [37, "3ce9d3ac5da5c28d5009"],
        ],
    ],
    "robodojo-omen-2_rig-2_adhoc_2ac0227f": [
        "omen-2_rig-2",
        0.75,
        "oar_robocurve_80118377224426388ec6",
        [
            [0, "56543f363ff9cdf8ebc2"],
            [13, "4028c0d55e046c3e4bc4"],
            [26, "53788341fba2c34692a8"],
            [39, "587257eb0ac84f7acb15"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_a6d9531f": [
        "a5_rig-1",
        0.3,
        "oar_robocurve_0b25d6c04303205bf642",
        [
            [0, "dedc8c310ce2bcaaa5ac"],
            [13, "63c7688055ecf623b68b"],
            [26, "4a2c156f5076b18f3d3c"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_6331f81d": [
        "omen-2_rig-1",
        0.5,
        "oar_robocurve_b0ea3f79eb82ed032f01",
        [
            [0, "6b7989b580ec21b7f652"],
            [13, "ea8e21f0cfdccc7a44ee"],
            [27, "011960758dbf0befa4a0"],
            [40, "88d60eb1643ef9ab01f9"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_830fa778": [
        "omen-2_rig-5",
        0.1,
        "oar_robocurve_d0b766dc7f027f74d94e",
        [
            [0, "20905911dce4ddace368"],
            [6, "09e76c92dc84b29d1dc6"],
            [12, "fad3b798bfd0eea5c0b0"],
            [17, "6e1b55d7d0be4d1732f6"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_3f05f521": [
        "a5_rig-5",
        0.2,
        "oar_robocurve_8e6815a620a7470e7df0",
        [
            [0, "6e40473243a97ced9a24"],
            [10, "891c0c7d36ec6ab6827c"],
            [21, "7ca32705eb0d273ac77f"],
            [31, "0e736a105b81feb27c7e"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_ee8adb54": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_deb851b1b9e8d35835d7",
        [[0, "0e121ff997ee24cd26f5"], [39, "8eced642be95d6c8db35"]],
    ],
    "robodojo-omen-2_rig-2_adhoc_87ce44d5": [
        "omen-2_rig-2",
        0.25,
        "oar_robocurve_9fe64b784c1224b5d4ba",
        [
            [0, "e54b878e843517fe1048"],
            [12, "ece51b971eb0241aa01f"],
            [24, "fe37e38f8d904419f35c"],
            [36, "01bbbbd02a8bad6bf09c"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_5616471e": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_3e00ff3756352db90554",
        [
            [0, "6b628e168413d588f9ea"],
            [9, "669b74fdd2310067577a"],
            [18, "c6e733d216e647fe84bf"],
            [26, "bbf9edfffb58b53ce310"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_8a0a1a93": [
        "omen_rig-1",
        0.1,
        "oar_robocurve_b94c2220a922afc69b78",
        [
            [0, "66845fd9ddb265ba1702"],
            [10, "95b48af46e8d34e52865"],
            [20, "6b508ce3e3138ff879df"],
            [29, "3c5bf2e1b0c6136832fb"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_86e4ec98": [
        "omen_rig-6",
        0.67,
        "oar_robocurve_21e50a732ec78533b128",
        [[0, "196393b95ca21f03a0b0"], [39, "d85b8493a16c2fac36c2"]],
    ],
    "robodojo-omen-2_rig-1_adhoc_f9cab7be": [
        "omen-2_rig-1",
        0.3,
        "oar_robocurve_71ddf7e5aad0c1dd568b",
        [[0, "65c7f10fbf3f95e21ca3"], [40, "919c0c2aa7ebefdb4b65"]],
    ],
    "robodojo-a5_rig-2_adhoc_3e071232": [
        "a5_rig-2",
        0.75,
        "oar_robocurve_f4a30b52a53e3d641df0",
        [
            [0, "2a1eef535be17b0b0e0c"],
            [11, "c7403e238b4577c97850"],
            [22, "04a163e2578a34a7327a"],
            [33, "9cafcdd2f5a8e48f4af9"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_d8f169f0": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_9105aeabf747fcf63b38",
        [
            [0, "301990a7699dcd5845eb"],
            [20, "9a9abe210d15b83310e1"],
            [39, "cfb9fed0d3bb16b93c27"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_46af747d": [
        "omen-2_rig-4",
        0.75,
        "oar_robocurve_b18c5ef0dc4cf179c26e",
        [
            [0, "4497ff9c9680d4ecbbb6"],
            [9, "254c41b5da023afc4636"],
            [19, "ef75a5bfff0bd905654e"],
            [28, "8e2923c2b1a2d2ab2f50"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_bd7ea0ac": [
        "a5_rig-4",
        0.83,
        "oar_robocurve_98251fb8e374e1f935d8",
        [
            [0, "acba793718926cd14b0b"],
            [20, "d6a2c719808f4244aa55"],
            [40, "7f96a1f8de25c4303b60"],
        ],
    ],
    "simple-omen-2_rig-3_adhoc_7cba6017": [
        "omen-2_rig-3",
        0.5,
        "oar_robocurve_b96d31aa7bb51761e1eb",
        [[0, "580026b622f076bac2db"], [24, "f000cde1b4ced8b574ba"]],
    ],
    "robodojo-omen-2_rig-4_adhoc_598d177f": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_77e96eac1bbe83a004af",
        [
            [0, "ef115a06909fc31513fa"],
            [5, "726ae1962b4b4cf47e87"],
            [10, "475c00e2efa1862225bd"],
            [14, "287b731b94be2ca75346"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_9a5d2942": [
        "omen-2_rig-5",
        0.25,
        "oar_robocurve_cae5bb6cd5df33dcbf8a",
        [
            [0, "2e20133a650f740bb6ac"],
            [13, "4ebfc468adbcd25a054d"],
            [27, "089f69534bfc020408b2"],
            [40, "f8b7a480c905920ddc36"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_608e8e68": [
        "omen-2_rig-3",
        0.5,
        "oar_robocurve_373890cb9323339fd4ea",
        [[0, "bba64caa64e52b24dcaa"], [30, "f6723a6a23ced7ce825b"]],
    ],
    "robodojo-omen-2_rig-4_adhoc_8c8375d7": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_70ffa79f5c7a13ca7ea4",
        [
            [0, "4e8d52cc6258d7591ed0"],
            [7, "6c4dd9c1517dc5388c83"],
            [14, "fcf432a2083bf82763b6"],
            [21, "22091373cef780765cd4"],
        ],
    ],
    "robodojo-a5_rig-4_adhoc_b8025073": [
        "a5_rig-4",
        0.67,
        "oar_robocurve_8c180a3999348710388b",
        [
            [0, "287bc6a29a81da357f7b"],
            [20, "cc3935a68e9e194c0082"],
            [40, "dca9ba09f91c63eafdf1"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_ad0b54d7": [
        "a5_rig-6",
        0.7,
        "oar_robocurve_6cfb0795c18b6906fe7f",
        [
            [0, "8547b18f1eac8171233e"],
            [13, "26cab018a539af4817e9"],
            [27, "382dd1e0f0fcd3284c9a"],
            [40, "e75cf6354c857f9757c6"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_1d67fc72": [
        "omen-2_rig-1",
        0.7,
        "oar_robocurve_b68c13a0577a07bccaf4",
        [
            [0, "422a2acbb169b019cf1d"],
            [20, "b5a338c43b6be0ba0c2d"],
            [40, "30fe43efac9408fb2967"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_f4796c77": [
        "a5_rig-2",
        0.75,
        "oar_robocurve_a175eaac799b6acca9f8",
        [
            [0, "2ee3f34addaed498db81"],
            [13, "33e955012b72aab17243"],
            [26, "fb76006a7b61aaae7634"],
            [39, "022deb4d800d0abee8d6"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_21196d56": [
        "omen_rig-1",
        0.3,
        "oar_robocurve_813cdc9099f28f9bbbfd",
        [[0, "1854e3fdf8a8c7d900e1"], [34, "f3ec7b6e6f848bb1cfc5"]],
    ],
    "robodojo-omen_rig-1_adhoc_2079c3c1": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_5987d38f5250b0c88786",
        [[0, "61856665a8b72db2d376"], [39, "6fbe9b8e4bf43be47179"]],
    ],
    "robodojo-a5_rig-5_adhoc_241a73f2": [
        "a5_rig-5",
        0.75,
        "oar_robocurve_6276d09c7bf26177e90b",
        [
            [0, "901423914ea5d361f22a"],
            [19, "9c74db496a13df8c762a"],
            [38, "2503580f07b5fe00e05e"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_2999db6d": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_4f20903c6bc8786ba67b",
        [
            [0, "d906345d58f51d8816bf"],
            [13, "2a42feaaa65d06c40e9b"],
            [26, "7821f2763eb1e3fd6629"],
            [39, "fcc369adf5d955b1c8ae"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_b9910f34": [
        "a5_rig-1",
        0.5,
        "oar_robocurve_4f7669247d6d3afde13a",
        [
            [0, "e4439524a55f6b331c3b"],
            [20, "125cb41c1298c62f66cc"],
            [40, "f1a97907a10d2f58f96c"],
        ],
    ],
    "robodojo-omen_rig-1_adhoc_4cda8030": [
        "omen_rig-1",
        0.5,
        "oar_robocurve_463158f1974ef01e845f",
        [
            [0, "24bfd09a2e94b17a139f"],
            [20, "9f27869c3a6d87093846"],
            [39, "a81cf9dd24a78faaf973"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_5f5cf464": [
        "omen-2_rig-5",
        0.1,
        "oar_robocurve_743535d1a1b9f6a3db1f",
        [
            [0, "9c74830d4f58abf9b188"],
            [8, "7f3c1ef29634213236a3"],
            [16, "493fc5409ed4f5aff036"],
            [24, "41ab432339fa7d8d261b"],
        ],
    ],
    "robodojo-a5_rig-1_adhoc_414242cc": [
        "a5_rig-1",
        0.25,
        "oar_robocurve_7e7bb6c05e7a054b6ffd",
        [
            [0, "7fc2feed355072e02863"],
            [12, "94d6a592f7cd85c481e4"],
            [24, "e8831981af96bd6a1e4f"],
            [36, "0ccea70e82ada8efb0a1"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_e43bbcff": [
        "omen_rig-2",
        0.1,
        "oar_robocurve_72bcae0886b7101a8a77",
        [
            [0, "13679f47c053887f37c0"],
            [13, "4ecf0766e3b08a177931"],
            [26, "6a86fe257aea4e8694b3"],
            [38, "95de9b5670d88d81e67f"],
        ],
    ],
    "robodojo-a5_rig-6_adhoc_3713f92a": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_6b8c63078c2736ca2538",
        [
            [0, "fca3155aef577088fc4d"],
            [13, "7173cb5e6487335b4c83"],
            [26, "6974397c85bb67ce99c4"],
            [38, "66a8afceb7b82700215e"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_aabd83d0": [
        "omen-2_rig-1",
        0.1,
        "oar_robocurve_b5cd247ec0e3590fc773",
        [
            [0, "2decdbc8247c4619f696"],
            [19, "97e8b753bf85463dfa8d"],
            [38, "f7aafde2753b31248a83"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_7919ab79": [
        "omen_rig-6",
        0.1,
        "oar_robocurve_6533d30c1df6acc3e602",
        [
            [0, "4a3926f54eefbdd846ec"],
            [10, "e1931befc09492514609"],
            [21, "6d9b8e346679d2990492"],
            [31, "c6155299e9c563dfb7b9"],
        ],
    ],
    "robodojo-a5_rig-5_adhoc_40fdec5a": [
        "a5_rig-5",
        0.25,
        "oar_robocurve_f53b438da7c1761352e0",
        [
            [0, "ccebbe846c5931977715"],
            [15, "6b3fae8b7ee0c8bd12ed"],
            [30, "30185fc51811eee3cc18"],
        ],
    ],
    "robodojo-omen_rig-6_adhoc_3c8bbc50": [
        "omen_rig-6",
        0.66,
        "oar_robocurve_38ca627358c2bd93c772",
        [[0, "6f7df3195d6a3a815386"], [40, "14818ac5f1caa0cfb050"]],
    ],
    "robodojo-a5_rig-6_adhoc_d72f8408": [
        "a5_rig-6",
        0.25,
        "oar_robocurve_116f9aa8b949a01fbe09",
        [
            [0, "ae5daf9fe3e27dadd2d9"],
            [13, "8afdeebdeba5463b20c4"],
            [26, "189769fae986ca24b941"],
            [39, "8e4491bb185350089a85"],
        ],
    ],
    "robodojo-omen-2_rig-1_adhoc_f0d1c9bf": [
        "omen-2_rig-1",
        0.3,
        "oar_robocurve_0c1f3fac29accd08b358",
        [
            [0, "308d75fff76fcbdd19e4"],
            [19, "9419e8b1cd0ce67852e2"],
            [38, "ee0fd7c12a728884d426"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_aecb78e2": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_5b6e803a3e5ea5db4bf6",
        [[0, "2de018cccefe338dfdd2"], [39, "90a7c052e2f3884a8182"]],
    ],
    "robodojo-omen-2_rig-4_adhoc_04fd2712": [
        "omen-2_rig-4",
        0.5,
        "oar_robocurve_63122097aa2f15ddb3ba",
        [
            [0, "411c1db4e873c920ee00"],
            [13, "1710a5bead7a70fc6f9b"],
            [26, "ca1eebaa538a4fc31e54"],
            [39, "617943ba0cdadd31a1be"],
        ],
    ],
    "robodojo-omen-2_rig-3_adhoc_e995e027": [
        "omen-2_rig-3",
        0.75,
        "oar_robocurve_b0bf038fd5e4790b7464",
        [
            [0, "c39f5990e9d062f34178"],
            [20, "336851c15f8fed83729b"],
            [39, "a8764797b14b5c1d6c29"],
        ],
    ],
    "robodojo-omen-2_rig-5_adhoc_86fd8afe": [
        "omen-2_rig-5",
        0.2,
        "oar_robocurve_416912e16909cd1aa741",
        [
            [0, "d757bde389637ce77ab0"],
            [11, "a25c11acde7d5b6694ea"],
            [23, "b42fb5bab4df213f6e5d"],
            [34, "ea7d6578cf85709b7f05"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_1f24e93b": [
        "omen_rig-2",
        0.5,
        "oar_robocurve_20973afc6e7c94d5bc55",
        [
            [0, "116ee931dec53abca753"],
            [18, "a9586483b0f0ad4bdb76"],
            [35, "f6f730422d4b763a1660"],
        ],
    ],
    "robodojo-omen-2_rig-4_adhoc_2e669c15": [
        "omen-2_rig-4",
        0.1,
        "oar_robocurve_326611e88fca38e274bf",
        [
            [0, "1778a8c670f8e98beddd"],
            [13, "f17955555ea793222d69"],
            [27, "aafbff9768408034f7c7"],
            [40, "ec733683e19b7bb66682"],
        ],
    ],
    "robodojo-omen_rig-2_adhoc_2bd45c6f": [
        "omen_rig-2",
        0.1,
        "oar_robocurve_6f4d200731a121ec9df1",
        [
            [0, "fa44ad2d95640e48187e"],
            [13, "0bd9dc70e67c3de3ba65"],
            [27, "2b14acc18e64303b0306"],
            [40, "36d296d56cd77d1ff8ce"],
        ],
    ],
    "robodojo-a5_rig-2_adhoc_0dcd3a59": [
        "a5_rig-2",
        0.75,
        "oar_robocurve_8909f29ebc94ee04f1c6",
        [
            [0, "5fd07159a883f1679e28"],
            [13, "66bb31b1593d861025c6"],
            [26, "58463313b2df3c435696"],
            [39, "012dc289774ea31d6f4d"],
        ],
    ],
}
INDEX_SHA = "13c99d48cc26f4e7a7b3cc7c46df156a30722941484175851169b3f3f8c98623"
RECEIPTS = {
    "oar_robocurve_c60459f4b90dbfea3680": [0, 117],
    "oar_robocurve_7aa2840f502a317160b5": [0, 133],
    "oar_robocurve_0f3b276fa723b07c9724": [0, 82],
    "oar_robocurve_bcebfecd9903cd1ba9fd": [0, 150],
    "oar_robocurve_f99aa2ec38c8ae8e26ef": [0, 209],
    "oar_robocurve_51b69612fbc9d0a2dfbb": [0, 67],
    "oar_robocurve_45a4bd65c707dea950c0": [0, 118],
    "oar_robocurve_14ab913d92f0cc40d967": [0, 232],
    "oar_robocurve_176084a8faacc3a15fec": [0, 124],
    "oar_robocurve_a75689cc738ea3fba24c": [0, 116],
    "oar_robocurve_9b88ac74cd91580808f4": [0, 117],
    "oar_robocurve_61729b4444c77019b197": [0, 134],
    "oar_robocurve_28b6ef51ca37e46f639a": [0, 115],
    "oar_robocurve_7f59a9dddd00921e48bc": [0, 108],
    "oar_robocurve_79780151b1f92e09e9bf": [0, 353],
    "oar_robocurve_93d617f668217fc0e66f": [0, 25],
    "oar_robocurve_83b831352114007bfe44": [0, 34],
    "oar_robocurve_14e6deceb1dbe7e57a54": [0, 27],
    "oar_robocurve_c808650251f5fc92da31": [0, 15],
    "oar_robocurve_c483cdb7970444f9fe54": [1, 29],
    "oar_robocurve_44882fbaf4cb66e00d9f": [0, 21],
    "oar_robocurve_3572909065b7d2436ae9": [0, 16],
    "oar_robocurve_078aa69aa33357408c91": [0, 38],
    "oar_robocurve_f63cdd3960ea518df7d1": [0, 38],
    "oar_robocurve_06e274dcbe49f94f8e66": [0, 38],
    "oar_robocurve_5c32dc291162cd38f9f1": [0, 34],
    "oar_robocurve_8f41bb2bca5cc12c30d2": [0, 38],
    "oar_robocurve_4ada050b9c55860e9516": [0, 35],
    "oar_robocurve_37a20bdd5de53c2a25b7": [0, 30],
    "oar_robocurve_5d2689f592cb8610718e": [0, 38],
    "oar_robocurve_581cf8eecef1ac775b37": [0, 38],
    "oar_robocurve_e4b1da3edcb4e5c12d12": [0, 36],
    "oar_robocurve_356ffc98b64998e7ff7f": [0, 28],
    "oar_robocurve_9b7f666b39e25520d630": [0, 39],
    "oar_robocurve_49a8c0ca08f20eb45ec0": [0, 28],
    "oar_robocurve_d931ca3d10ba8d8e787b": [0, 38],
    "oar_robocurve_c4d9f03ed8ac229375da": [0, 29],
    "oar_robocurve_26cab938e661621fbf52": [0, 26],
    "oar_robocurve_f2b31a203ecf13829537": [0, 37],
    "oar_robocurve_dd53ee185aaadf259b34": [0, 36],
    "oar_robocurve_01e386d0449a7c821f91": [0, 38],
    "oar_robocurve_95b1e4bf0e14089b3805": [0, 38],
    "oar_robocurve_df3af551e7bfdd8f35d7": [0, 33],
    "oar_robocurve_15ceaa845b5dfca251e6": [0, 35],
    "oar_robocurve_ab6ebee567ec8b295cbc": [0, 38],
    "oar_robocurve_92f8fd60d98f98891606": [0, 38],
    "oar_robocurve_9631156d8d0886e02fff": [0, 38],
    "oar_robocurve_f5ad0d409c2b535f6ffb": [0, 39],
    "oar_robocurve_a025f38cb31a4b524869": [0, 36],
    "oar_robocurve_01572cef661f9272afc1": [0, 37],
    "oar_robocurve_8ad6789c7a8bf30a81d1": [0, 38],
    "oar_robocurve_dd9eb1e18ec3979ff2f7": [0, 37],
    "oar_robocurve_56a18fc96658379460a2": [0, 38],
    "oar_robocurve_67d9577596f8167b03de": [0, 32],
    "oar_robocurve_4fdb44dfdb665ec6cdb0": [0, 36],
    "oar_robocurve_053748a2340087f61b58": [0, 39],
    "oar_robocurve_e97163de0597eabc8282": [0, 32],
    "oar_robocurve_589ae077affa762a9e3c": [0, 39],
    "oar_robocurve_4c57922340c13be2c3a5": [0, 35],
    "oar_robocurve_66b36ab1de2fa1f1a503": [0, 38],
    "oar_robocurve_22c2daedd12d534ea44c": [0, 35],
    "oar_robocurve_694b27a7fc0bda885bef": [0, 38],
    "oar_robocurve_a421465066563c5e3717": [0, 37],
    "oar_robocurve_4c6639b3dd8a54ada30f": [0, 38],
    "oar_robocurve_fb390bec20904a75a96c": [0, 32],
    "oar_robocurve_e100a6da1ea240035d51": [0, 31],
    "oar_robocurve_827a7368fcb0e283e639": [0, 38],
    "oar_robocurve_77351391d680a175f3e3": [0, 35],
    "oar_robocurve_bd07c5a74d023b8bf853": [0, 39],
    "oar_robocurve_7f61f4f833145b7d8103": [0, 38],
    "oar_robocurve_3012d4d1fd6a7704d11f": [0, 38],
    "oar_robocurve_4ed6d52882ceed3f5275": [0, 36],
    "oar_robocurve_61ff38312920f4a9d5ad": [0, 25],
    "oar_robocurve_b28ebc84a9c6406fadb3": [0, 30],
    "oar_robocurve_ec59445bba6fb8c11f29": [0, 36],
    "oar_robocurve_0a79948e83d95af6eb76": [0, 37],
    "oar_robocurve_7973666a0f8ed3f853f5": [0, 34],
    "oar_robocurve_771acfeabea877a4098d": [0, 38],
    "oar_robocurve_775f2a69c2311e12d49a": [0, 38],
    "oar_robocurve_4244705216e924fdc588": [3, 75],
    "oar_robocurve_e37aa7aaafd1b1fc376c": [3, 95],
    "oar_robocurve_b1afdcb2fb04b3480694": [3, 86],
    "oar_robocurve_1564f744bcc83fe833cd": [4, 83],
    "oar_robocurve_fc4473d42365259710dc": [3, 76],
    "oar_robocurve_5c07b981dc825fc84079": [5, 79],
    "oar_robocurve_2029129bf282f1d46649": [4, 65],
    "oar_robocurve_1e9604c95f9faae414a9": [4, 74],
    "oar_robocurve_f58b1b7d139c4f64eadb": [3, 83],
    "oar_robocurve_6881b980a6b8085df0a4": [3, 97],
    "oar_robocurve_6d6c8dde249c60eaa782": [3, 76],
    "oar_robocurve_042e5cbeae8964e94455": [4, 81],
    "oar_robocurve_62f3f9f57e9af9813c9a": [3, 93],
    "oar_robocurve_59fdcfab1ac9f6a990db": [3, 74],
    "oar_robocurve_f172f5d78738c2c87c74": [3, 102],
    "oar_robocurve_f09ecaa0121f69984f22": [3, 97],
    "oar_robocurve_b10b5f3da011183361c0": [3, 66],
    "oar_robocurve_e0cf71f3c819f9e2c796": [3, 83],
    "oar_robocurve_4e8fcac377c07eb3ace0": [3, 68],
    "oar_robocurve_3af3550945c3f34264d5": [3, 82],
    "oar_robocurve_a9f24ef7df928a2587fe": [4, 89],
    "oar_robocurve_7adfd66c056c6ce9c9de": [3, 88],
    "oar_robocurve_7a73cf627a8136a3f972": [3, 66],
    "oar_robocurve_c07c1235c8cdc8530861": [5, 70],
    "oar_robocurve_619b07250a9c01b153e0": [3, 89],
    "oar_robocurve_0d7969f0fc7f9907107b": [6, 77],
    "oar_robocurve_537fefcb7b01b1049ab7": [3, 91],
    "oar_robocurve_1dbd56e9f1450d1f70f2": [3, 89],
    "oar_robocurve_6a91a60ba59a21a48fba": [3, 79],
    "oar_robocurve_5f48fe0d286f3edb3640": [3, 81],
    "oar_robocurve_a744fd29c12c40ea31a6": [4, 74],
    "oar_robocurve_7ddec85f4a937202202f": [3, 78],
    "oar_robocurve_c65de7ec995116def8b5": [4, 83],
    "oar_robocurve_09c2155c2bead27784ef": [3, 79],
    "oar_robocurve_dfedfda7b440b78497f1": [3, 75],
    "oar_robocurve_5daaa10e5cffa4a70422": [5, 87],
    "oar_robocurve_ebf9c1026bb966055e76": [3, 93],
    "oar_robocurve_6f36a3889a81af2bcb0f": [3, 105],
    "oar_robocurve_fbdbec8b3c854ea8ce37": [3, 87],
    "oar_robocurve_8f19b015412789d7aca9": [5, 61],
    "oar_robocurve_f7ea71b03647775e7544": [3, 81],
    "oar_robocurve_72af7c17e0f2b16c40a9": [3, 74],
    "oar_robocurve_cd4cce6acf865d6735df": [2, 84],
    "oar_robocurve_ce858991ed11f094ecf5": [5, 59],
    "oar_robocurve_883c677afeffa9e75c48": [3, 81],
    "oar_robocurve_2464cb504f04760cda59": [3, 93],
    "oar_robocurve_2a466cfe015b918fbc6f": [3, 80],
    "oar_robocurve_3a5e10e10981a257dbec": [3, 86],
    "oar_robocurve_692162b9c0f5f6b846a0": [2, 103],
    "oar_robocurve_b40e1f5b7d2dcb4eb9f7": [3, 94],
    "oar_robocurve_4ad347608a7c355e4881": [3, 86],
    "oar_robocurve_301e7f344526f73c244c": [3, 87],
    "oar_robocurve_ca6abeab443c40d691ef": [3, 87],
    "oar_robocurve_fe1adf694ebc50f74d13": [3, 96],
    "oar_robocurve_cdbbec641925f4a2e4b8": [3, 71],
    "oar_robocurve_b0f2fefc08f9f9f938cb": [3, 82],
    "oar_robocurve_05474a9541770d3addb5": [3, 81],
    "oar_robocurve_89ac35b780bc717526fa": [3, 78],
    "oar_robocurve_1390de531719f5492513": [2, 113],
    "oar_robocurve_099189b90641643859df": [4, 99],
    "oar_robocurve_fce80e087f323e2f5c4f": [3, 85],
    "oar_robocurve_63a8eddbac333a40fd57": [3, 78],
    "oar_robocurve_2231ae510aa910a260da": [2, 117],
    "oar_robocurve_7a9e89bf303fffd922f4": [3, 92],
    "oar_robocurve_e5634a54ee030afe8bdb": [3, 51],
    "oar_robocurve_64ad952d376f330764a8": [3, 102],
    "oar_robocurve_b833c52ab8336a3639c5": [3, 86],
    "oar_robocurve_5bc7a5e011abbf82ef66": [6, 84],
    "oar_robocurve_89c3fc0eae928be4ede1": [3, 73],
    "oar_robocurve_dde7b85532253034c05f": [3, 95],
    "oar_robocurve_e6e9f2f85cfbfd5228e1": [3, 85],
    "oar_robocurve_8b149fc5d1325c44ac74": [4, 67],
    "oar_robocurve_78b1caecfdbed461c921": [4, 93],
    "oar_robocurve_b4e1c75d048c008e18eb": [3, 101],
    "oar_robocurve_3397c5235bf969324ad5": [5, 96],
    "oar_robocurve_69659ff6e2dc26e0953b": [3, 83],
    "oar_robocurve_3f050e2058d4a5583b90": [3, 93],
    "oar_robocurve_22e7ed6dc36ea1922948": [3, 84],
    "oar_robocurve_39462d87e0607a3e1554": [4, 74],
    "oar_robocurve_fce6cfb309c85bcb9f6a": [3, 76],
    "oar_robocurve_d540fdc2005662b4be52": [4, 86],
    "oar_robocurve_9c842c2945d101a72b00": [3, 61],
    "oar_robocurve_71b8ae22ba6ec7ec7a02": [6, 79],
    "oar_robocurve_38742378920ef0023dee": [3, 76],
    "oar_robocurve_ae513cf3c2409b904171": [5, 69],
    "oar_robocurve_b9db9148148223b1d933": [3, 98],
    "oar_robocurve_d2d7ec98a3e1bf3b8ce6": [3, 87],
    "oar_robocurve_a5b9ab3caab8989180b8": [3, 116],
    "oar_robocurve_fb1528797d687452458c": [0, 35],
    "oar_robocurve_70c0d302a2f6dd7b4b46": [0, 34],
    "oar_robocurve_ba2ab024519f399529e4": [0, 28],
    "oar_robocurve_0aa77191818ec527958b": [0, 37],
    "oar_robocurve_3e06f069ede1e3ad8566": [0, 38],
    "oar_robocurve_d5109cbb79c8ac666992": [0, 31],
    "oar_robocurve_dc6cae4bf7e2091688fb": [0, 32],
    "oar_robocurve_cbf490d73d44cbe900cb": [0, 39],
    "oar_robocurve_ad6c56f925eedd8e6b88": [0, 39],
    "oar_robocurve_d2b715c4d7763d3e1941": [0, 39],
    "oar_robocurve_f24b9d8224941e237d40": [0, 38],
    "oar_robocurve_4a0d2341fbffa8ab210c": [0, 27],
    "oar_robocurve_b6e8a1b07f319190ec1e": [0, 38],
    "oar_robocurve_c70987360d2199b0a0db": [0, 35],
    "oar_robocurve_3508fe735986de8dcf34": [0, 27],
    "oar_robocurve_d75631b0034785208c34": [0, 38],
    "oar_robocurve_a7af248130157afd1221": [0, 37],
    "oar_robocurve_7e31febf56e28a35327f": [0, 38],
    "oar_robocurve_6f701c0d60eff65dfd04": [0, 35],
    "oar_robocurve_8af28df5bfc4e6fb280d": [0, 35],
    "oar_robocurve_667dfc0a57688631907b": [0, 31],
    "oar_robocurve_b23491b7c0ab38aaa650": [0, 30],
    "oar_robocurve_601fa020d1c6934f7c44": [0, 16],
    "oar_robocurve_ac540b9123696106f970": [0, 39],
    "oar_robocurve_f0a163fa67f7611f4c6c": [0, 38],
    "oar_robocurve_4d6a6867c24a42bc39cf": [0, 37],
    "oar_robocurve_1af18ec0c590b4481eae": [0, 16],
    "oar_robocurve_7720a9dffdf856584274": [0, 37],
    "oar_robocurve_83a59fb37bed0b1bf6a4": [0, 35],
    "oar_robocurve_80855195c3383d849525": [0, 38],
    "oar_robocurve_d33fa52f4fafbaadde02": [0, 36],
    "oar_robocurve_2ff978070ea94d7f0b9e": [0, 34],
    "oar_robocurve_08835b92f9581a6a58cc": [0, 28],
    "oar_robocurve_e0e4e903b7afe1389c12": [0, 30],
    "oar_robocurve_7d6fb0c2f15b7cb74957": [0, 35],
    "oar_robocurve_6b100786f9f73828b99c": [0, 31],
    "oar_robocurve_14c6fd2333b5ecea7865": [0, 37],
    "oar_robocurve_8c03dd49764349e7952b": [0, 39],
    "oar_robocurve_bfe17bf644c7b4553e93": [0, 32],
    "oar_robocurve_8b31aa76c176f503cf9f": [0, 38],
    "oar_robocurve_3eb1af583532740dc05b": [0, 38],
    "oar_robocurve_8ed4ce7b2b10cf026b43": [0, 37],
    "oar_robocurve_ef9d2c632e38440ee2e3": [0, 38],
    "oar_robocurve_afd7397e3d97345c41b2": [0, 26],
    "oar_robocurve_7ed50d6cd30303ee8b45": [0, 37],
    "oar_robocurve_68193470f733d446c046": [0, 38],
    "oar_robocurve_d872780477fe8fae72c8": [0, 39],
    "oar_robocurve_89bd7372fa7fba7306ea": [0, 39],
    "oar_robocurve_8ff7f3f1cacce19df015": [0, 32],
    "oar_robocurve_4c5c882ddf15d0ed2bd5": [0, 39],
    "oar_robocurve_9c23c824daa6d6bbed67": [0, 38],
    "oar_robocurve_730eeadc6d2b879ae229": [0, 37],
    "oar_robocurve_53278d721c11b98dcb35": [0, 38],
    "oar_robocurve_d470ed7cb21caf59fd52": [0, 37],
    "oar_robocurve_3642e0a98179a4c6ee3c": [0, 39],
    "oar_robocurve_3eca76d985c8d849676a": [0, 38],
    "oar_robocurve_e043fdea2c5448b06613": [0, 39],
    "oar_robocurve_b7dd73fdf3a962b83a16": [0, 39],
    "oar_robocurve_3140f920c80273ac9299": [0, 39],
    "oar_robocurve_7ea0aedf1e332860efc3": [0, 33],
    "oar_robocurve_e14fa2b22f7da31acb6d": [0, 24],
    "oar_robocurve_7f4620884aeb9d2fa672": [0, 38],
    "oar_robocurve_ae13844b39ee310beae7": [0, 38],
    "oar_robocurve_be4ce6364e3bd6d439e2": [0, 28],
    "oar_robocurve_7fa87ce193ae4b57dab8": [0, 29],
    "oar_robocurve_8eedcc8e8d4f9d098514": [0, 39],
    "oar_robocurve_2a4f97c0f19af3cddc21": [0, 38],
    "oar_robocurve_32df394f1a128f818a62": [0, 38],
    "oar_robocurve_c3bf4acf8253f1f0ef06": [0, 36],
    "oar_robocurve_d1250fd3a2d4b70bbbb5": [0, 39],
    "oar_robocurve_2e69c940fd0b1b6a2931": [0, 39],
    "oar_robocurve_58629c58f7bbab95de13": [0, 33],
    "oar_robocurve_313e4d75722cdfb0e2f7": [0, 39],
    "oar_robocurve_65e379335d1ab4991c07": [0, 24],
    "oar_robocurve_331ee6b16e99f8e142e4": [0, 38],
    "oar_robocurve_61a3c60a468876b4a110": [0, 35],
    "oar_robocurve_3279b1b3fd999b07df33": [0, 36],
    "oar_robocurve_d3e326d1dd47cd8e3776": [0, 39],
    "oar_robocurve_7e94b606e90ed6949d73": [0, 29],
    "oar_robocurve_fb6ca82c2f09045a22f1": [0, 27],
    "oar_robocurve_ce8a105c77b6f0367a4a": [0, 30],
    "oar_robocurve_07a1d9b457dc6430cd16": [0, 32],
    "oar_robocurve_ec788b24e91a45ddbd4a": [0, 35],
    "oar_robocurve_f5c270c7137b428237da": [0, 38],
    "oar_robocurve_8918903f038e922fdbb6": [0, 38],
    "oar_robocurve_07d8f4087d996002e020": [0, 31],
    "oar_robocurve_b12f24141c00bc8652a6": [0, 35],
    "oar_robocurve_9b5f15faa4cf8572860b": [0, 25],
    "oar_robocurve_7f78a6ab36a6ebf29a60": [0, 26],
    "oar_robocurve_909c5c7316adaf1927bb": [0, 33],
    "oar_robocurve_c0e67276772ce809bfb3": [0, 37],
    "oar_robocurve_a8487a64ab787738ff49": [0, 37],
    "oar_robocurve_24685be69966f72f216b": [0, 34],
    "oar_robocurve_b080c7ee390d2a1b99f4": [0, 37],
    "oar_robocurve_e283bd251131d1e71579": [0, 39],
    "oar_robocurve_77a1ca9a597d0e5bf798": [0, 34],
    "oar_robocurve_0fef3065807bd8cb2d70": [0, 37],
    "oar_robocurve_95064f35866a16fd4256": [0, 30],
    "oar_robocurve_e2caad010b3d43e82e4b": [0, 36],
    "oar_robocurve_65646c308fc8625c4270": [0, 24],
    "oar_robocurve_eaa16976924bf5d27200": [0, 38],
    "oar_robocurve_48b1d577129667106fac": [0, 32],
    "oar_robocurve_2d1ca708c3b6cdeb24cf": [0, 36],
    "oar_robocurve_0b25d6c04303205bf642": [0, 25],
    "oar_robocurve_b0ea3f79eb82ed032f01": [0, 39],
    "oar_robocurve_8e6815a620a7470e7df0": [0, 30],
    "oar_robocurve_b94c2220a922afc69b78": [0, 28],
    "oar_robocurve_f4a30b52a53e3d641df0": [0, 32],
    "oar_robocurve_9105aeabf747fcf63b38": [0, 38],
    "oar_robocurve_98251fb8e374e1f935d8": [0, 39],
    "oar_robocurve_8c180a3999348710388b": [0, 39],
    "oar_robocurve_6cfb0795c18b6906fe7f": [0, 39],
    "oar_robocurve_b68c13a0577a07bccaf4": [0, 39],
    "oar_robocurve_a175eaac799b6acca9f8": [0, 38],
    "oar_robocurve_6276d09c7bf26177e90b": [0, 37],
    "oar_robocurve_4f20903c6bc8786ba67b": [0, 38],
    "oar_robocurve_4f7669247d6d3afde13a": [0, 39],
    "oar_robocurve_463158f1974ef01e845f": [0, 38],
    "oar_robocurve_7e7bb6c05e7a054b6ffd": [0, 35],
    "oar_robocurve_72bcae0886b7101a8a77": [0, 37],
    "oar_robocurve_6b8c63078c2736ca2538": [0, 37],
    "oar_robocurve_b5cd247ec0e3590fc773": [0, 37],
    "oar_robocurve_6533d30c1df6acc3e602": [0, 30],
    "oar_robocurve_f53b438da7c1761352e0": [0, 29],
    "oar_robocurve_116f9aa8b949a01fbe09": [0, 38],
    "oar_robocurve_0c1f3fac29accd08b358": [0, 37],
    "oar_robocurve_b0bf038fd5e4790b7464": [0, 38],
    "oar_robocurve_416912e16909cd1aa741": [0, 33],
    "oar_robocurve_20973afc6e7c94d5bc55": [0, 34],
    "oar_robocurve_326611e88fca38e274bf": [0, 39],
    "oar_robocurve_6f4d200731a121ec9df1": [0, 39],
    "oar_robocurve_8909f29ebc94ee04f1c6": [0, 38],
}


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
