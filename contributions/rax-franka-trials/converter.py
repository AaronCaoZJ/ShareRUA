"""RAX Franka and RB-Y1 physical execution trials | Local ShareRUA conversion | CC-BY-4.0
Runhan Huang and the RAX team (Harvard University, NVIDIA, UC Berkeley, MIT and Stanford University) released the sessions. ShareRUA Maintainers (StarVLA Community) sliced trials, labeled progress and results, projected the robot interactions and verified the conversion.
Read only the original non-video session archives. Hashed tool and operator identifiers map the existing trial annotations to native messages. No recorded program is executed.
Python 3.10+. Install with pip install requests Pillow.
Run converter.py --out review for three samples, --all --out data for the capped set.
Use --source-dir PATH to reuse a local author snapshot. --offline prohibits network access.
Keep original terms and attribution. Never execute recorded commands or actions."""

import argparse, base64, hashlib, io, json, os, re, tarfile, shutil
from pathlib import Path
from collections import Counter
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


SOURCE = "rax"
REV = "0dfbce2c07293a725c05fc7db2d2a7873f11606a"
ROOT = "https://huggingface.co/datasets/robot-agent-exploration/robot-session-logs/resolve/0dfbce2c07293a725c05fc7db2d2a7873f11606a/"
SAMPLE = [
    "20261003T235019Z_find_the_cube_aa6d82",
    "20261004T131834Z_air_fry_pan_dbb6a4",
    "20261006T132109Z_swipe_table_9f3e18",
]
CAP = 20
EXPECTED_COUNT = 8
ANNOTATED = True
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
        "source_attribution": "Runhan Huang and the RAX team (Harvard University, NVIDIA, UC Berkeley, MIT and Stanford University) released the sessions. ShareRUA Maintainers (StarVLA Community) sliced trials, labeled progress and results, projected the robot interactions and verified the conversion.",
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
        "upstream_hf_dataset_id": "robot-agent-exploration/robot-session-logs",
        "upstream_hf_revision": "0dfbce2c07293a725c05fc7db2d2a7873f11606a",
        "upstream_source_url": "https://huggingface.co/datasets/robot-agent-exploration/robot-session-logs/tree/0dfbce2c07293a725c05fc7db2d2a7873f11606a",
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
ANNOTATIONS_SHA256 = "ec6b9df8bf0f565528d01b07960491d0940f3dfd129efac7b6d1ecc8f97ebb17"
TRIALS = {
    "20261003T235019Z_find_the_cube_aa6d82": [
        "oar_rax_8d00dcf5d39bcfc00222",
        "franka/20261003T235019Z_find_the_cube_aa6d82/20261003T235019Z_find_the_cube_aa6d82.tar",
        "45cc9ee6c1141542bc5e0969ec8cb7d65f54d857c6358b492d5fe19cd0fc50df",
        [
            ["e131", "a1a9f8931ddc4917cd6f11dbc", True],
            ["e132", "t1a9f8931ddc4917cd6f11dbc", False],
            ["e134", "abc15d4283d9fc5caa8be119f", True],
            ["e135", "tbc15d4283d9fc5caa8be119f", False],
            ["e139", "abeb7a7bd7d22378bb4648284", True],
            ["e140", "tbeb7a7bd7d22378bb4648284", False],
            ["e141", "a8da21f756edbb403e3c47896", True],
            ["e142", "t8da21f756edbb403e3c47896", False],
            ["e143", "a0d8a39566080f0e08df7041f", True],
            ["e144", "t0d8a39566080f0e08df7041f", False],
            ["e146", "a4b7121855ed408003946f0d4", True],
            ["e147", "t4b7121855ed408003946f0d4", False],
            ["e149", "acdd1e7e1aeef4c0c9e0ffdee", True],
            ["e150", "tcdd1e7e1aeef4c0c9e0ffdee", False],
            ["e152", "aaec3935c4080d708f653f5dc", True],
            ["e153", "taec3935c4080d708f653f5dc", False],
            ["e154", "a214c276d8260a3c942e7b207", True],
            ["e155", "t214c276d8260a3c942e7b207", False],
            ["e157", "aea1406031f2c0a4240a097af", True],
            ["e158", "tea1406031f2c0a4240a097af", False],
            ["e159", "a6582c11042ca11086480f213", True],
            ["e160", "t6582c11042ca11086480f213", False],
            ["e161", "a397f3b1245eb15629e8643ae", True],
            ["e162", "t397f3b1245eb15629e8643ae", False],
            ["e164", "aca7412dc0da322a12b46c052", True],
            ["e165", "tca7412dc0da322a12b46c052", False],
            ["e169", "a0a21c9272813091dc5924895", True],
            ["e170", "t0a21c9272813091dc5924895", False],
            ["e172", "a02b37343ac0d50034707e903", True],
            ["e173", "t02b37343ac0d50034707e903", False],
            ["e174", "a8849e990c73cc403768674c2", True],
            ["e175", "t8849e990c73cc403768674c2", False],
            ["e176", "af4f6441851bd42a3bb3a9a93", True],
            ["e177", "tf4f6441851bd42a3bb3a9a93", False],
            ["e179", "ae330abc236cf376ecf1f1827", True],
            ["e180", "te330abc236cf376ecf1f1827", False],
            ["e181", "a16e640437a97dcc6c82e34b9", True],
            ["e182", "t16e640437a97dcc6c82e34b9", False],
            ["e183", "a662776906bfdf48e7021912a", True],
            ["e184", "t662776906bfdf48e7021912a", False],
            ["e185", "ab973ef93845178fa8cec11f5", True],
            ["e186", "tb973ef93845178fa8cec11f5", False],
            ["e188", "a4d1d63b33196976b8513b4a4", True],
            ["e189", "t4d1d63b33196976b8513b4a4", False],
        ],
    ],
    "20261004T131834Z_air_fry_pan_dbb6a4": [
        "oar_rax_387dbebf70bb78cf72d0",
        "franka/20261004T131834Z_air_fry_pan_dbb6a4/20261004T131834Z_air_fry_pan_dbb6a4.tar",
        "f42bc81da5e0924ee12e630c29c1bc5c0fe29b1e43ef60ee4944cb20c60b67d0",
        [
            ["e34", "a7b311f0747c1928bc3409365", True],
            ["e35", "t7b311f0747c1928bc3409365", False],
            ["e38", "ab3a5dcd49ed13119edd19218", True],
            ["e39", "tb3a5dcd49ed13119edd19218", False],
            ["e40", "a8facca7fe855ab4721d0a863", True],
            ["e41", "t8facca7fe855ab4721d0a863", False],
            ["e65", "udb810fd46ea57edd268348df", False],
            ["e105", "ab80a2403ea7efb68ba6b0886", True],
            ["e106", "tb80a2403ea7efb68ba6b0886", False],
            ["e107", "a0b0668377bcb3072abe55bc1", True],
            ["e108", "t0b0668377bcb3072abe55bc1", False],
            ["e136", "a81787e0aef2ac1d087fbeee5", True],
            ["e137", "t81787e0aef2ac1d087fbeee5", False],
            ["e171", "aa087774bc5f2805ddb2930d5", True],
            ["e172", "ta087774bc5f2805ddb2930d5", False],
            ["e176", "a4288aa86bc55e0270741211a", True],
            ["e177", "t4288aa86bc55e0270741211a", False],
            ["e178", "a76a9b55043c1e8298129c67e", True],
            ["e179", "t76a9b55043c1e8298129c67e", False],
            ["e181", "a3822bf706473689bc14eb100", True],
            ["e182", "t3822bf706473689bc14eb100", False],
            ["e183", "a39d42c76401622fddb6ed72b", True],
            ["e184", "t39d42c76401622fddb6ed72b", False],
            ["e193", "acb555c4e2128c853612507c0", True],
            ["e194", "tcb555c4e2128c853612507c0", False],
            ["e195", "a1fb7dfe5569673eb58173a13", True],
            ["e196", "t1fb7dfe5569673eb58173a13", False],
            ["e198", "a706e3438a732983e8f3f136f", True],
            ["e199", "t706e3438a732983e8f3f136f", False],
            ["e201", "a55f693a78aafa68b769e0932", True],
            ["e202", "t55f693a78aafa68b769e0932", False],
            ["e203", "a59ea898e16beaf4a1053acca", True],
            ["e204", "t59ea898e16beaf4a1053acca", False],
            ["e206", "a7028e5a6db6467488731c88a", True],
            ["e207", "t7028e5a6db6467488731c88a", False],
            ["e209", "a8ea7355e344215dbc4feceac", True],
            ["e210", "t8ea7355e344215dbc4feceac", False],
            ["e211", "a738af6e86dcb66eaaefb0eb8", True],
            ["e212", "t738af6e86dcb66eaaefb0eb8", False],
            ["e213", "aaf3e7966240c1996d3dd0516", True],
            ["e214", "taf3e7966240c1996d3dd0516", False],
            ["e216", "ab707986754a286610d403e54", True],
            ["e217", "tb707986754a286610d403e54", False],
            ["e218", "a54e7beb23fb92f33f765c8c5", True],
            ["e219", "t54e7beb23fb92f33f765c8c5", False],
            ["e220", "aaac9f0ceac308c8673e9033d", True],
            ["e221", "taac9f0ceac308c8673e9033d", False],
            ["e223", "a00e71ae410adc926c63ef5dc", True],
            ["e224", "t00e71ae410adc926c63ef5dc", False],
            ["e225", "a62eab53e0640105da84f5a70", True],
            ["e226", "t62eab53e0640105da84f5a70", False],
            ["e227", "a027f8e789906d1b2345bdf4d", True],
            ["e228", "t027f8e789906d1b2345bdf4d", False],
            ["e233", "a4104a209b215d5cc01ef4700", True],
            ["e234", "t4104a209b215d5cc01ef4700", False],
            ["e235", "a7ff6fea5a605917761123236", True],
            ["e236", "t7ff6fea5a605917761123236", False],
            ["e238", "a421b8cb5f435e1ade088875b", True],
            ["e239", "t421b8cb5f435e1ade088875b", False],
            ["e240", "ac23530ec53ed3555f175fea0", True],
            ["e241", "tc23530ec53ed3555f175fea0", False],
            ["e242", "afc0a2471ca4a3e0444428c11", True],
            ["e243", "tfc0a2471ca4a3e0444428c11", False],
            ["e245", "a76ec0ea2077575f8f83482cc", True],
            ["e246", "t76ec0ea2077575f8f83482cc", False],
            ["e265", "a6554ea833302d4bfa4871293", True],
            ["e266", "t6554ea833302d4bfa4871293", False],
            ["e267", "ac82dd0d733276c08f274fc08", True],
            ["e268", "tc82dd0d733276c08f274fc08", False],
            ["e279", "a892eeefbb8ea8ed422241dd9", True],
            ["e280", "t892eeefbb8ea8ed422241dd9", False],
            ["e284", "a2a1f6853b0c4115d69a44d07", True],
            ["e285", "t2a1f6853b0c4115d69a44d07", False],
            ["e287", "a9ca8742c7ce4caf59f098f82", False],
            ["e288", "t9ca8742c7ce4caf59f098f82", False],
            ["e305", "ad8b60ede53bbb5a8e1ccf68e", True],
            ["e306", "td8b60ede53bbb5a8e1ccf68e", False],
            ["e307", "a8aab97a8639a36554d0be02d", True],
            ["e308", "t8aab97a8639a36554d0be02d", False],
            ["e310", "aefc00739531e8c869ef19a32", True],
            ["e311", "tefc00739531e8c869ef19a32", False],
            ["e312", "add16921cddf6823873265cd3", True],
            ["e313", "tdd16921cddf6823873265cd3", False],
            ["e315", "acd7bf64b95b32272344afcb2", True],
            ["e317", "tcd7bf64b95b32272344afcb2", False],
            ["e319", "a39f82aed85ced1d341b8b608", True],
            ["e320", "t39f82aed85ced1d341b8b608", False],
            ["e321", "a8dd86a796f11b47e89dae8e5", True],
            ["e322", "t8dd86a796f11b47e89dae8e5", False],
            ["e324", "a6d040c2a482fed1caf3d2710", True],
            ["e325", "t6d040c2a482fed1caf3d2710", False],
            ["e326", "a7c59f95af4234ebfff16dce9", True],
            ["e327", "t7c59f95af4234ebfff16dce9", False],
            ["e329", "aad29baf1d835d43075747e50", True],
            ["e330", "tad29baf1d835d43075747e50", False],
            ["e332", "a7186484143361e7296b320c0", True],
            ["e333", "t7186484143361e7296b320c0", False],
            ["e335", "ad4efb506904a48496f5df972", True],
            ["e336", "td4efb506904a48496f5df972", False],
            ["e347", "a0ea56e2be1806b2c887205c9", True],
            ["e348", "t0ea56e2be1806b2c887205c9", False],
            ["e358", "a52ec5f447ae2323294daf7d9", True],
            ["e359", "t52ec5f447ae2323294daf7d9", False],
            ["e360", "ac35ae1324ce1e0972afa576b", True],
            ["e361", "tc35ae1324ce1e0972afa576b", False],
            ["e363", "a51ec77cf52f28676ca926a35", False],
            ["e364", "t51ec77cf52f28676ca926a35", False],
            ["e366", "acdce6581a817fb0ff6f330b7", True],
            ["e367", "tcdce6581a817fb0ff6f330b7", False],
            ["e370", "a7fd9f37f47613eb5197a4965", True],
            ["e371", "t7fd9f37f47613eb5197a4965", False],
            ["e372", "a2fa07b908ff7c1dac4fee566", True],
            ["e373", "t2fa07b908ff7c1dac4fee566", False],
            ["e375", "a667d37334e0f7d2d9482d06f", True],
            ["e376", "t667d37334e0f7d2d9482d06f", False],
            ["e377", "a4edc0bbf1e4cce140fef7baf", True],
            ["e378", "a08173777ad67fc6a19a82662", True],
            ["e379", "t4edc0bbf1e4cce140fef7baf", False],
            ["e380", "t08173777ad67fc6a19a82662", False],
            ["e382", "a2c481ff5d76e07081472bdcf", True],
            ["e383", "t2c481ff5d76e07081472bdcf", False],
            ["e384", "a5c6937b2dda736bc507ed7d5", True],
            ["e385", "t5c6937b2dda736bc507ed7d5", False],
            ["e387", "a0ab2e022ed954e2082ccb356", True],
            ["e388", "t0ab2e022ed954e2082ccb356", False],
            ["e389", "a1c1ae893f23962ee8b440587", True],
            ["e390", "t1c1ae893f23962ee8b440587", False],
            ["e392", "ac24b11becf636d94f2fd6249", True],
            ["e393", "tc24b11becf636d94f2fd6249", False],
            ["e394", "a17de1aedbb8cc65df32688a6", True],
            ["e395", "t17de1aedbb8cc65df32688a6", False],
            ["e397", "a87e1e6374abba7ed0e07d85c", True],
            ["e398", "t87e1e6374abba7ed0e07d85c", False],
            ["e399", "ab72f54dfcd053cfc6c5e4df2", True],
            ["e400", "tb72f54dfcd053cfc6c5e4df2", False],
            ["e403", "a777b660ef9e3c39aadc276c7", True],
            ["e404", "t777b660ef9e3c39aadc276c7", False],
            ["e405", "a7184b409363f6277a0846654", True],
            ["e406", "t7184b409363f6277a0846654", False],
            ["e407", "a7b0f77584e94ba5a59e27023", True],
            ["e408", "t7b0f77584e94ba5a59e27023", False],
            ["e409", "a26609de23f6785911e124d77", True],
            ["e410", "t26609de23f6785911e124d77", False],
            ["e412", "aeee4baa3c9ae9e4dd7ef3177", True],
            ["e413", "teee4baa3c9ae9e4dd7ef3177", False],
            ["e414", "a5a6ab547d78c0c83b9e45a3d", True],
            ["e415", "t5a6ab547d78c0c83b9e45a3d", False],
            ["e426", "a15f0fcfc295fdb60a65819d7", True],
            ["e427", "t15f0fcfc295fdb60a65819d7", False],
            ["e428", "a0eff147d2a03c70a9726ef4d", True],
            ["e429", "t0eff147d2a03c70a9726ef4d", False],
            ["e431", "ac62d787393a8f94d8813251c", True],
            ["e432", "tc62d787393a8f94d8813251c", False],
            ["e433", "ac581f78029cdd3f186996709", True],
            ["e434", "tc581f78029cdd3f186996709", False],
            ["e436", "a87c102ec95319bca3bfb159f", True],
            ["e437", "t87c102ec95319bca3bfb159f", False],
            ["e439", "a6431c418563ec98b5704ae9b", True],
            ["e441", "t6431c418563ec98b5704ae9b", False],
            ["e443", "a1384ff50c4e600c38d1c2546", True],
            ["e444", "t1384ff50c4e600c38d1c2546", False],
            ["e445", "a50d0073a6e72b5c3a4977d90", True],
            ["e446", "t50d0073a6e72b5c3a4977d90", False],
            ["e447", "a6f357cead08608bb154210eb", True],
            ["e448", "t6f357cead08608bb154210eb", False],
            ["e450", "a4e0f565feb2ebc2c9f74173b", True],
            ["e451", "t4e0f565feb2ebc2c9f74173b", False],
            ["e453", "ac55e003cc9f7cb83f77d5751", True],
            ["e454", "tc55e003cc9f7cb83f77d5751", False],
            ["e455", "a513fe471453c74b01512dcc5", True],
            ["e456", "t513fe471453c74b01512dcc5", False],
            ["e457", "a59636c071f48f0a486a8a90e", True],
            ["e458", "t59636c071f48f0a486a8a90e", False],
            ["e459", "ad4f2ed62a20fa929d69c6434", True],
            ["e460", "td4f2ed62a20fa929d69c6434", False],
            ["e472", "a93b7b0144d8f0d97bfd0c2dd", True],
            ["e473", "t93b7b0144d8f0d97bfd0c2dd", False],
            ["e478", "a60ec2461a6ea428dccf98d3c", True],
            ["e479", "t60ec2461a6ea428dccf98d3c", False],
            ["e480", "a518b1abd67d7306145294cbb", True],
            ["e481", "t518b1abd67d7306145294cbb", False],
            ["e482", "afe194ce213ab14933e7a4766", True],
            ["e483", "tfe194ce213ab14933e7a4766", False],
            ["e484", "a2962a83128eca4855ec3ab69", True],
            ["e485", "t2962a83128eca4855ec3ab69", False],
            ["e487", "a5ba64a490b7054e262624d57", False],
            ["e488", "t5ba64a490b7054e262624d57", False],
            ["e490", "a80eb55e5ee661c758445f81f", True],
            ["e491", "t80eb55e5ee661c758445f81f", False],
            ["e493", "a049af8a07372883e46c61967", True],
            ["e494", "t049af8a07372883e46c61967", False],
            ["e495", "a5df4f0075b2057bdf24a9187", True],
            ["e496", "t5df4f0075b2057bdf24a9187", False],
            ["e497", "aa4174a9744d6f28345fd7f23", True],
            ["e498", "ta4174a9744d6f28345fd7f23", False],
            ["e499", "aff83b0f6e014f7e67dcb084c", True],
            ["e500", "tff83b0f6e014f7e67dcb084c", False],
        ],
    ],
    "20261006T132109Z_swipe_table_9f3e18": [
        "oar_rax_b9e56743f8f137e933a5",
        "franka/20261006T132109Z_swipe_table_9f3e18/20261006T132109Z_swipe_table_9f3e18.tar",
        "5a596d4e12d64e73ee537be0f4b48c9e063f9d2d7a7caa5f8d064e39477d2651",
        [
            ["e232", "ac54fd2f394b40fa448d5d9ac", True],
            ["e233", "tc54fd2f394b40fa448d5d9ac", False],
            ["e235", "abf9c026e9bcc263b7b733290", False],
            ["e236", "tbf9c026e9bcc263b7b733290", False],
            ["e237", "abd38314ce042b548ff1e43a4", True],
            ["e238", "tbd38314ce042b548ff1e43a4", False],
            ["e253", "ab86e81040a3b054b8987648b", True],
            ["e254", "a50ab0a89b54a2ffa9abc615c", True],
            ["e255", "ae9d293939894bbb72e8408bc", True],
            ["e256", "tb86e81040a3b054b8987648b", False],
            ["e257", "t50ab0a89b54a2ffa9abc615c", False],
            ["e258", "te9d293939894bbb72e8408bc", False],
            ["e260", "a0ad2b57b52569897f880e6aa", True],
            ["e261", "t0ad2b57b52569897f880e6aa", False],
            ["e262", "aa37f2c46622274b68ee06457", True],
            ["e263", "ta37f2c46622274b68ee06457", False],
            ["e265", "afca80e44798f1c93ad932825", True],
            ["e267", "tfca80e44798f1c93ad932825", False],
            ["e269", "a53bd3d751b0180f668a3ef35", True],
            ["e270", "a73f2bc473000a6d5386c6565", True],
            ["e271", "a61eda98610e6c26823f1ea73", True],
            ["e272", "t53bd3d751b0180f668a3ef35", False],
            ["e273", "t73f2bc473000a6d5386c6565", False],
            ["e274", "t61eda98610e6c26823f1ea73", False],
            ["e276", "a96320b9d57c29800e0a7bc31", True],
            ["e277", "aba7a17551ec3bac6d71f25db", False],
            ["e278", "t96320b9d57c29800e0a7bc31", False],
            ["e279", "tba7a17551ec3bac6d71f25db", False],
            ["e281", "ad0ab810375acfd2582c82158", True],
            ["e282", "td0ab810375acfd2582c82158", False],
            ["e284", "a156973f791f6bc6d2c1f95d7", True],
            ["e285", "af6a75c5c868c2a54746b6b3d", True],
            ["e286", "ad09067aa7f1ef4d25b169af0", True],
            ["e287", "t156973f791f6bc6d2c1f95d7", False],
            ["e288", "tf6a75c5c868c2a54746b6b3d", False],
            ["e289", "td09067aa7f1ef4d25b169af0", False],
            ["e294", "ae543151e0fdfc59e036e83c0", True],
            ["e295", "a7a13ffea4ad7cfc89d6f0568", True],
            ["e296", "te543151e0fdfc59e036e83c0", False],
            ["e297", "t7a13ffea4ad7cfc89d6f0568", False],
            ["e309", "a2e81d91447c5d3df2b5498d0", True],
            ["e310", "a9d48c30d35483388bbee9bc2", True],
            ["e311", "a3956ee7956aab7ea0da61151", True],
            ["e312", "a6dba34b961d3591c197e5545", True],
            ["e313", "a02fd8fb8ae73e072a88db89b", True],
            ["e314", "a3121937f782de9adc4e54a2c", True],
            ["e315", "t2e81d91447c5d3df2b5498d0", False],
            ["e316", "t9d48c30d35483388bbee9bc2", False],
            ["e317", "t3956ee7956aab7ea0da61151", False],
            ["e318", "t6dba34b961d3591c197e5545", False],
            ["e319", "t02fd8fb8ae73e072a88db89b", False],
            ["e320", "t3121937f782de9adc4e54a2c", False],
            ["e327", "abb85c1bd8ab35a1b95edf7a1", False],
            ["e328", "tbb85c1bd8ab35a1b95edf7a1", False],
            ["e339", "afa98b341cca33afaddeb4e25", True],
            ["e340", "tfa98b341cca33afaddeb4e25", False],
            ["e351", "a474e838e14053774789748b4", True],
            ["e352", "ac4885b53db3effbcde4a004b", True],
            ["e353", "afbcec1fd901411111862c645", True],
            ["e354", "t474e838e14053774789748b4", False],
            ["e355", "tc4885b53db3effbcde4a004b", False],
            ["e356", "tfbcec1fd901411111862c645", False],
            ["e358", "a5dcbd4c095c813a07dff0b62", True],
            ["e359", "a5e7228772a30fb3deb05fef6", True],
            ["e360", "t5dcbd4c095c813a07dff0b62", False],
            ["e361", "t5e7228772a30fb3deb05fef6", False],
            ["e362", "ae094c1e0fccd09e0c12d300b", True],
            ["e363", "te094c1e0fccd09e0c12d300b", False],
            ["e365", "a6d03e30423c4a0b661eb0bf7", True],
            ["e367", "t6d03e30423c4a0b661eb0bf7", False],
            ["e369", "a29c69977b003b555dacf9132", True],
            ["e370", "t29c69977b003b555dacf9132", False],
            ["e372", "a8ba6d15a6ef2c040ae4fd006", True],
            ["e373", "a3c37c183a0bda942843a9c5f", True],
            ["e374", "acf54fb2a55eead3eef9d70c9", True],
            ["e375", "a8c680af45206630804b25a40", True],
            ["e376", "aeed8e5626736194a01b35508", True],
            ["e377", "a50bec302e0c505e313ad2f27", True],
            ["e378", "a7d8ade029ab75e28a6912475", True],
            ["e379", "ae6dadfc953ae4c426ce31b1d", True],
            ["e380", "t8ba6d15a6ef2c040ae4fd006", False],
            ["e381", "t3c37c183a0bda942843a9c5f", False],
            ["e382", "tcf54fb2a55eead3eef9d70c9", False],
            ["e383", "t8c680af45206630804b25a40", False],
            ["e384", "teed8e5626736194a01b35508", False],
            ["e385", "t50bec302e0c505e313ad2f27", False],
            ["e386", "t7d8ade029ab75e28a6912475", False],
            ["e387", "te6dadfc953ae4c426ce31b1d", False],
        ],
    ],
    "20261007T024357Z_peg_insertion_cc65b7": [
        "oar_rax_af1fded0f7ddbdb0b37c",
        "franka/20261007T024357Z_peg_insertion_cc65b7/20261007T024357Z_peg_insertion_cc65b7.tar",
        "6cadb619cb798124f2de92b9718fa541300ab5cf12087542f965a439b0c35bbf",
        [
            ["e24", "a953fabe3def1627a7d109a9f", True],
            ["e25", "t953fabe3def1627a7d109a9f", False],
            ["e47", "ab3a37c07d4f0fde55dbe590f", True],
            ["e48", "tb3a37c07d4f0fde55dbe590f", False],
            ["e49", "a499fced8950a12208fc89184", True],
            ["e50", "t499fced8950a12208fc89184", False],
            ["e63", "a5f7386603a2298a5d4158980", True],
            ["e64", "t5f7386603a2298a5d4158980", False],
            ["e65", "a163dce62dbe162d06b30002e", True],
            ["e66", "t163dce62dbe162d06b30002e", False],
            ["e67", "aa5c1c98d819357e59bf0e702", True],
            ["e68", "ta5c1c98d819357e59bf0e702", False],
            ["e94", "u02cb131e325b0f701139a744", False],
            ["e146", "af16664e2960175e4ad9907e7", True],
            ["e147", "tf16664e2960175e4ad9907e7", False],
            ["e149", "ae692a8fd2405bacee1ce86fb", True],
            ["e150", "a1f7b8bbd03e9f8ece67f50b4", True],
            ["e151", "te692a8fd2405bacee1ce86fb", False],
            ["e152", "t1f7b8bbd03e9f8ece67f50b4", False],
            ["e153", "a66c71028ce81673fc62af2fb", True],
            ["e154", "t66c71028ce81673fc62af2fb", False],
            ["e176", "a4d136fc71b3952f88f9e9992", True],
            ["e177", "t4d136fc71b3952f88f9e9992", False],
            ["e178", "a5945ca4c57d69b150e638b99", True],
            ["e179", "t5945ca4c57d69b150e638b99", False],
            ["e181", "a09287e22c1dbde2c62305d1c", True],
            ["e182", "t09287e22c1dbde2c62305d1c", False],
            ["e183", "af383ee53e0c793c8d58bed4c", True],
            ["e184", "tf383ee53e0c793c8d58bed4c", False],
            ["e192", "a41c24768bec7ca0125423043", True],
            ["e193", "t41c24768bec7ca0125423043", False],
            ["e195", "ac0f5535e6668def7cca1722c", True],
            ["e196", "a11d662f7fbc66af97102f858", True],
            ["e197", "tc0f5535e6668def7cca1722c", False],
            ["e198", "t11d662f7fbc66af97102f858", False],
            ["e199", "a9b29ffee5bf3a535019e613e", True],
            ["e200", "t9b29ffee5bf3a535019e613e", False],
            ["e225", "afeb756ae1f6b9beb32e834c8", True],
            ["e226", "tfeb756ae1f6b9beb32e834c8", False],
            ["e228", "a73d06db45d31f680289d789d", True],
            ["e229", "t73d06db45d31f680289d789d", False],
            ["e230", "abf03282739802b83d785b147", True],
            ["e231", "tbf03282739802b83d785b147", False],
            ["e233", "abda36c35d0db6106c1d1c7ba", True],
            ["e234", "tbda36c35d0db6106c1d1c7ba", False],
            ["e235", "ab6ef5f67f7b1334c1fbd4ab7", True],
            ["e236", "tb6ef5f67f7b1334c1fbd4ab7", False],
            ["e238", "a517f7a785f50ee38b746c469", True],
            ["e239", "t517f7a785f50ee38b746c469", False],
            ["e244", "a7fa39c22176718cb932f4e91", True],
            ["e245", "t7fa39c22176718cb932f4e91", False],
            ["e247", "ab9a7d0746e09e2246ace3c79", True],
            ["e248", "tb9a7d0746e09e2246ace3c79", False],
            ["e249", "ae52eba75f0a7151a66f9342c", True],
            ["e250", "te52eba75f0a7151a66f9342c", False],
            ["e252", "a4ffce9fd88c1e8d86447c983", True],
            ["e253", "t4ffce9fd88c1e8d86447c983", False],
            ["e254", "a9c88372a593b13f368402226", True],
            ["e255", "t9c88372a593b13f368402226", False],
            ["e256", "ae0a8149eb4420f06a783f697", True],
            ["e257", "te0a8149eb4420f06a783f697", False],
            ["e272", "afae93cd9485e854b6ee7742f", True],
            ["e273", "tfae93cd9485e854b6ee7742f", False],
            ["e275", "a615ccbbc0e83bd9295655b44", True],
            ["e276", "t615ccbbc0e83bd9295655b44", False],
            ["e278", "a71a9d4f9161beef0d259058c", True],
            ["e279", "t71a9d4f9161beef0d259058c", False],
            ["e280", "a3085ff51408f86eea0611dcd", True],
            ["e281", "t3085ff51408f86eea0611dcd", False],
            ["e282", "a0f7e93d427b80d057a6a44b8", True],
            ["e283", "t0f7e93d427b80d057a6a44b8", False],
            ["e290", "a0052cb1b3a905630bf4234ae", True],
            ["e291", "t0052cb1b3a905630bf4234ae", False],
            ["e292", "addb9c785c1b502a3a9bdd8c4", True],
            ["e293", "tddb9c785c1b502a3a9bdd8c4", False],
            ["e294", "a342729dde522d18e2b6d37e4", True],
            ["e295", "t342729dde522d18e2b6d37e4", False],
            ["e302", "adaa33cca91f0cfcbf8c5498a", True],
            ["e303", "a22efdc54aa6214e4da46d5eb", True],
            ["e304", "tdaa33cca91f0cfcbf8c5498a", False],
            ["e305", "t22efdc54aa6214e4da46d5eb", False],
            ["e307", "a7a79d8a7b90b37d5a8d9c24a", True],
            ["e308", "t7a79d8a7b90b37d5a8d9c24a", False],
            ["e309", "aa2bf7bf81edabe38714972f5", True],
            ["e310", "ta2bf7bf81edabe38714972f5", False],
            ["e312", "a09929bfce43bb492c7f77d53", True],
            ["e313", "t09929bfce43bb492c7f77d53", False],
            ["e314", "a211f476668eb05ec6c62270b", True],
            ["e315", "t211f476668eb05ec6c62270b", False],
            ["e317", "a5d03abee1402308b97787611", True],
            ["e318", "t5d03abee1402308b97787611", False],
            ["e319", "a2e59dec64f04a3e339a3d0e4", True],
            ["e320", "t2e59dec64f04a3e339a3d0e4", False],
            ["e325", "aa3b028087437c6dfcf4c665d", True],
            ["e326", "ta3b028087437c6dfcf4c665d", False],
            ["e327", "a3685cd2d65041eea10eae546", True],
            ["e328", "t3685cd2d65041eea10eae546", False],
            ["e330", "a743cae2142aba7a5868b4b1c", True],
            ["e331", "a29dcddeccc77c4ce711372c5", True],
            ["e332", "t743cae2142aba7a5868b4b1c", False],
            ["e333", "t29dcddeccc77c4ce711372c5", False],
            ["e334", "a329f2eaddc52e56985708795", True],
            ["e335", "t329f2eaddc52e56985708795", False],
            ["e337", "aa1bcf9745dc3b47654658429", True],
            ["e338", "ta1bcf9745dc3b47654658429", False],
            ["e340", "a23b84ac1f2d79b7bd8cf4586", True],
            ["e341", "a25ace1d14edb420634233842", True],
            ["e342", "t23b84ac1f2d79b7bd8cf4586", False],
            ["e343", "t25ace1d14edb420634233842", False],
            ["e345", "a5dbc9ee2f136c697e6c7a8af", True],
            ["e346", "t5dbc9ee2f136c697e6c7a8af", False],
            ["e347", "a6104d1c4065de7cf59011a43", True],
            ["e348", "t6104d1c4065de7cf59011a43", False],
            ["e374", "a12a3909e5ef70c64f876b3f9", True],
            ["e375", "t12a3909e5ef70c64f876b3f9", False],
            ["e376", "a5fcba9c3de0d5825854f67c9", False],
            ["e377", "t5fcba9c3de0d5825854f67c9", False],
            ["e379", "af4cf964319ad71b358dd8cd8", True],
            ["e380", "tf4cf964319ad71b358dd8cd8", False],
            ["e381", "aec62174b4944ab0dd341f860", True],
            ["e382", "tec62174b4944ab0dd341f860", False],
            ["e383", "a7b3ea4503a4559a90c7d1a80", True],
            ["e384", "t7b3ea4503a4559a90c7d1a80", False],
            ["e393", "a0123dfa8d0d531dbac2a0221", True],
            ["e394", "t0123dfa8d0d531dbac2a0221", False],
            ["e395", "a183d9b7082420961153a5712", True],
            ["e396", "t183d9b7082420961153a5712", False],
            ["e397", "a805d1f72327c58edabd659bd", True],
            ["e398", "t805d1f72327c58edabd659bd", False],
            ["e399", "a428943115bb9582dfd7a26c1", True],
            ["e400", "t428943115bb9582dfd7a26c1", False],
            ["e402", "aea2ed2897ddade8253830ade", True],
            ["e403", "tea2ed2897ddade8253830ade", False],
            ["e407", "a600f8e18d8c74ed40295348e", True],
            ["e408", "a1291990d82da937cb474869c", True],
            ["e409", "t600f8e18d8c74ed40295348e", False],
            ["e410", "t1291990d82da937cb474869c", False],
            ["e411", "a65b5b0ed7ce37367fb5f643b", True],
            ["e412", "t65b5b0ed7ce37367fb5f643b", False],
            ["e424", "ab03d0d85ba46b047efa07ff9", True],
            ["e425", "tb03d0d85ba46b047efa07ff9", False],
            ["e427", "ad518660a6e169d5a85121516", True],
            ["e428", "ae9283a07e76d5edf4f4a550b", True],
            ["e429", "td518660a6e169d5a85121516", False],
            ["e430", "te9283a07e76d5edf4f4a550b", False],
            ["e431", "ac8bc3bf97804172ca5559f71", True],
            ["e432", "tc8bc3bf97804172ca5559f71", False],
            ["e433", "a5b9629de8b3f37a12ec0ab37", True],
            ["e434", "t5b9629de8b3f37a12ec0ab37", False],
        ],
    ],
    "20261009T000539Z_pnp_box_f75f61": [
        "oar_rax_cc9a6a324c5ed6cc25a0",
        "rby1/20261009T000539Z_pnp_box_f75f61/20261009T000539Z_pnp_box_f75f61.tar",
        "6ff2e1047d4755a1982c17867bf9e4bfc59d28aac3645338398f774f601c75e2",
        [
            ["e949", "a443ec2602292b86fefce29dd", True],
            ["e950", "aafc23bb48e020c3ffff5d5ae", True],
            ["e951", "t443ec2602292b86fefce29dd", False],
            ["e952", "tafc23bb48e020c3ffff5d5ae", False],
            ["e954", "aa1171735d42027af9aa61945", True],
            ["e955", "ta1171735d42027af9aa61945", False],
            ["e957", "a26595db38f42a0910f20e11d", True],
            ["e958", "t26595db38f42a0910f20e11d", False],
            ["e966", "aa86aa05cfc0597cde1e8b12a", False],
            ["e967", "ta86aa05cfc0597cde1e8b12a", False],
            ["e969", "afe1fd107e6390a180fa5734a", True],
            ["e970", "tfe1fd107e6390a180fa5734a", False],
            ["e972", "a000d41fc16bab1ad11433cb9", True],
            ["e973", "t000d41fc16bab1ad11433cb9", False],
            ["e975", "aebe071362ca1783d3e2abaca", True],
            ["e976", "tebe071362ca1783d3e2abaca", False],
            ["e977", "a20a9128c48aeff8100e61594", False],
            ["e978", "t20a9128c48aeff8100e61594", False],
            ["e980", "aca57a2dab5a2b1258b1aa35f", True],
            ["e981", "tca57a2dab5a2b1258b1aa35f", False],
            ["e983", "afb9d41100033d28dc5704591", False],
            ["e984", "tfb9d41100033d28dc5704591", False],
            ["e986", "a0feaabaed7dbc2a5f7ba302d", True],
            ["e987", "t0feaabaed7dbc2a5f7ba302d", False],
            ["e988", "adfaa69ad1e2da6c3ac11cc9c", False],
            ["e989", "tdfaa69ad1e2da6c3ac11cc9c", False],
            ["e994", "a9ace694b3d69ba2aeac11c4c", True],
            ["e995", "t9ace694b3d69ba2aeac11c4c", False],
            ["e997", "ac4453a7398a93f53696bc4be", False],
            ["e998", "tc4453a7398a93f53696bc4be", False],
            ["e1002", "a78aec28b704d35f893a53e2e", False],
            ["e1003", "t78aec28b704d35f893a53e2e", False],
            ["e1004", "ufb61aba648ccb059cf49e939", False],
            ["e1011", "ab74513cc27e0a8e9520d2619", False],
            ["e1012", "tb74513cc27e0a8e9520d2619", False],
            ["e1017", "acb0ee189792e3b2ee0a652c2", True],
            ["e1018", "tcb0ee189792e3b2ee0a652c2", False],
            ["e1019", "a9668959c03d8418ba697441c", False],
            ["e1020", "t9668959c03d8418ba697441c", False],
            ["e1022", "a37dadcab7bb11bf020b85d1b", True],
            ["e1023", "t37dadcab7bb11bf020b85d1b", False],
            ["e1025", "a791d140a5790c9911b8c7ceb", True],
            ["e1026", "t791d140a5790c9911b8c7ceb", False],
            ["e1028", "a421085ee783449bcefcc3654", False],
            ["e1029", "t421085ee783449bcefcc3654", False],
            ["e1031", "a63df2b2cdd94a15342b52f73", True],
            ["e1032", "t63df2b2cdd94a15342b52f73", False],
            ["e1034", "ae954c62002fdbd42da97cced", False],
            ["e1035", "te954c62002fdbd42da97cced", False],
            ["e1037", "a797c8634aeec1e9a0b707d8f", True],
            ["e1038", "t797c8634aeec1e9a0b707d8f", False],
            ["e1043", "a2709abda5d05fd5be078b5bc", True],
            ["e1044", "t2709abda5d05fd5be078b5bc", False],
            ["e1046", "a85e43d2466d6c83a19b3f26a", True],
            ["e1047", "t85e43d2466d6c83a19b3f26a", False],
            ["e1048", "aaf4eb6e72763cd4f85ae26b9", True],
            ["e1049", "taf4eb6e72763cd4f85ae26b9", False],
        ],
    ],
    "20261009T185605Z_push_chair_4ab505": [
        "oar_rax_40ec03f502ff49d2ef39",
        "rby1/20261009T185605Z_push_chair_4ab505/20261009T185605Z_push_chair_4ab505.tar",
        "7fe31235f37717c3052d91ab5b4b380f81b62e6030b97f77e12dd0510382c124",
        [
            ["e1207", "a0fa8d45e02c19d002ac38d5e", True],
            ["e1208", "a06dd29b2494f714e9320bd87", True],
            ["e1210", "t0fa8d45e02c19d002ac38d5e", False],
            ["e1211", "t06dd29b2494f714e9320bd87", False],
            ["e1215", "a216bfb68d06d564c9384f23e", True],
            ["e1216", "t216bfb68d06d564c9384f23e", False],
            ["e1218", "a8328070ff95e2561f3eb11ff", True],
            ["e1219", "aadc6e2953577d18213a59a15", True],
            ["e1220", "t8328070ff95e2561f3eb11ff", False],
            ["e1221", "tadc6e2953577d18213a59a15", False],
            ["e1222", "a85b8c3adcb8fd9ebf57a0aba", False],
            ["e1223", "t85b8c3adcb8fd9ebf57a0aba", False],
            ["e1225", "a2951c0b7d4cdccad63ac5139", True],
            ["e1226", "a364af773b383e844a619377b", True],
            ["e1227", "t2951c0b7d4cdccad63ac5139", False],
            ["e1228", "t364af773b383e844a619377b", False],
            ["e1229", "a4abd6496e22023dfab536ede", False],
            ["e1230", "t4abd6496e22023dfab536ede", False],
            ["e1232", "a428e74c9cd8d06fa1a14229d", True],
            ["e1233", "t428e74c9cd8d06fa1a14229d", False],
            ["e1235", "abcdb9091b9fa4c418f236973", True],
            ["e1236", "tbcdb9091b9fa4c418f236973", False],
            ["e1238", "a8bde2405400b4448d13501f7", True],
            ["e1239", "t8bde2405400b4448d13501f7", False],
            ["e1241", "afcc8a0795fca6dd0ce0a5bbb", True],
            ["e1242", "tfcc8a0795fca6dd0ce0a5bbb", False],
            ["e1244", "a884f3d00df54e9e5116b95f2", True],
            ["e1245", "t884f3d00df54e9e5116b95f2", False],
            ["e1246", "a35205529a6e9d4f166f196c0", False],
            ["e1247", "a29b9ab005220737283c8d738", True],
            ["e1248", "t35205529a6e9d4f166f196c0", False],
            ["e1249", "t29b9ab005220737283c8d738", False],
            ["e1251", "aefaf23a4efb3b6eb845a8466", True],
            ["e1252", "afc4c7285d5abfdf473ae832e", True],
            ["e1253", "a872ea25d47866330ec560928", True],
            ["e1254", "tefaf23a4efb3b6eb845a8466", False],
            ["e1255", "tfc4c7285d5abfdf473ae832e", False],
            ["e1256", "t872ea25d47866330ec560928", False],
            ["e1258", "a5b8a8160acb940040a9c4288", True],
            ["e1259", "a97f4803775d62afb7fc725d0", True],
            ["e1260", "t5b8a8160acb940040a9c4288", False],
            ["e1261", "t97f4803775d62afb7fc725d0", False],
            ["e1262", "a38928e7ad719c0348af00d44", True],
            ["e1263", "t38928e7ad719c0348af00d44", False],
            ["e1265", "aa7369850f72fd703ef74fd71", True],
            ["e1266", "ta7369850f72fd703ef74fd71", False],
            ["e1268", "ad459a85f49b64c744dcec78e", True],
            ["e1269", "a3ed89a0982017c0dd73cc744", True],
            ["e1270", "td459a85f49b64c744dcec78e", False],
            ["e1271", "t3ed89a0982017c0dd73cc744", False],
            ["e1273", "ab7f42cdb51e003e1f6b13e40", True],
            ["e1274", "tb7f42cdb51e003e1f6b13e40", False],
            ["e1276", "a99aac7a9b7bd2675efd6c49f", True],
            ["e1277", "t99aac7a9b7bd2675efd6c49f", False],
            ["e1278", "a01d758a88ee91d2dc130e851", True],
            ["e1279", "t01d758a88ee91d2dc130e851", False],
            ["e1280", "ac3ed7a3c7f310c562e4ade41", False],
            ["e1281", "tc3ed7a3c7f310c562e4ade41", False],
            ["e1283", "ad5ab9fb0b478ef00b26e8eba", True],
            ["e1284", "td5ab9fb0b478ef00b26e8eba", False],
            ["e1286", "ae694416cb124f08bea1bd48a", True],
            ["e1287", "te694416cb124f08bea1bd48a", False],
            ["e1289", "a7b0154cfdc1d657e4af888a6", True],
            ["e1290", "t7b0154cfdc1d657e4af888a6", False],
            ["e1292", "a952e370b581c67c26d8d2628", True],
            ["e1293", "t952e370b581c67c26d8d2628", False],
            ["e1295", "a402d5de7cb0af6bc7ead846d", True],
            ["e1296", "t402d5de7cb0af6bc7ead846d", False],
            ["e1297", "a1cf8864ca7d3eda12633578c", False],
            ["e1298", "t1cf8864ca7d3eda12633578c", False],
        ],
    ],
    "20261010T011251Z_compositional_manipulation_aa1adf": [
        "oar_rax_8a2840f9e7abc039b880",
        "rby1/20261010T011251Z_compositional_manipulation_aa1adf/20261010T011251Z_compositional_manipulation_aa1adf.tar",
        "6ae1cc76e34aac9717c8075b6cd10096e82e1613a028bf21de25890b35fc2b7b",
        [
            ["e2940", "a8f86333f13fbbd04b82a259e", True],
            ["e2941", "a666064e853a8dd0f75ebde26", True],
            ["e2942", "t8f86333f13fbbd04b82a259e", False],
            ["e2943", "t666064e853a8dd0f75ebde26", False],
            ["e2944", "a3960a621c82fa572cd0f520e", True],
            ["e2945", "t3960a621c82fa572cd0f520e", False],
            ["e2946", "aa0f515666a5c9c26f187dfa7", True],
            ["e2947", "ta0f515666a5c9c26f187dfa7", False],
            ["e2948", "a9ea7e450cbaa444df5f98bca", True],
            ["e2949", "t9ea7e450cbaa444df5f98bca", False],
            ["e2950", "a029828d251b00521471c9334", True],
            ["e2951", "t029828d251b00521471c9334", False],
            ["e2956", "a2281b4e6e9e6f94821fb7bb1", True],
            ["e2957", "t2281b4e6e9e6f94821fb7bb1", False],
            ["e2959", "aac9de67531bdf830d15b6917", True],
            ["e2960", "tac9de67531bdf830d15b6917", False],
            ["e2961", "a3477220c8d8b7a8069054887", True],
            ["e2962", "aa112bc905299c27adb388f9e", True],
            ["e2963", "t3477220c8d8b7a8069054887", False],
            ["e2964", "ta112bc905299c27adb388f9e", False],
            ["e2965", "a55ffeac7450a30dfb3fc1ba6", True],
            ["e2966", "t55ffeac7450a30dfb3fc1ba6", False],
            ["e2968", "af2074ca83047f31d94b025f8", False],
            ["e2969", "tf2074ca83047f31d94b025f8", False],
            ["e2985", "acc7a6c3818da582989c4c667", True],
            ["e2986", "tcc7a6c3818da582989c4c667", False],
            ["e2987", "a05eda996d6c5babc48e3f0fa", True],
            ["e2988", "t05eda996d6c5babc48e3f0fa", False],
            ["e2989", "a0013ffa0927b5f252a3a5f52", True],
            ["e2990", "t0013ffa0927b5f252a3a5f52", False],
            ["e2992", "afb99a9041fdac68354f34f58", True],
            ["e2993", "tfb99a9041fdac68354f34f58", False],
            ["e2995", "ae82ca044ec9a291dde0697b4", True],
            ["e2996", "te82ca044ec9a291dde0697b4", False],
            ["e2997", "a176153d2b33fcc716f60f91e", True],
            ["e2998", "afc7a4a54c4cef2010eda8253", True],
            ["e2999", "t176153d2b33fcc716f60f91e", False],
            ["e3000", "tfc7a4a54c4cef2010eda8253", False],
            ["e3001", "a78627007078aceb1c9a6f5e4", True],
            ["e3002", "t78627007078aceb1c9a6f5e4", False],
            ["e3003", "a747e47f995dd9a2b0b872b9b", True],
            ["e3004", "t747e47f995dd9a2b0b872b9b", False],
            ["e3014", "a696838524b3456ed341f9bed", True],
            ["e3015", "t696838524b3456ed341f9bed", False],
            ["e3017", "a098e11fabe72c32f84c0ecc7", True],
            ["e3018", "ac4ad4b06ede6c07dc919c505", True],
            ["e3019", "t098e11fabe72c32f84c0ecc7", False],
            ["e3020", "tc4ad4b06ede6c07dc919c505", False],
            ["e3021", "a99b3b95076ab1938dd7af8db", True],
            ["e3022", "t99b3b95076ab1938dd7af8db", False],
            ["e3024", "adfcd18af1fef89dac5c57357", True],
            ["e3025", "tdfcd18af1fef89dac5c57357", False],
            ["e3026", "a1407a901eb7d2d2ad1fb5178", True],
            ["e3027", "t1407a901eb7d2d2ad1fb5178", False],
            ["e3029", "a26927b0a62430ffd488d43f1", True],
            ["e3030", "t26927b0a62430ffd488d43f1", False],
            ["e3031", "a249d685f77c9b538eae48283", True],
            ["e3032", "t249d685f77c9b538eae48283", False],
            ["e3033", "a5a002f92e4051c06ba6b8c72", True],
            ["e3034", "afc6592a8fcfa49e644602461", True],
            ["e3035", "t5a002f92e4051c06ba6b8c72", False],
            ["e3036", "tfc6592a8fcfa49e644602461", False],
            ["e3038", "a1cbca2a622eb824ef2a076b4", True],
            ["e3039", "t1cbca2a622eb824ef2a076b4", False],
            ["e3040", "a19d39d20d194c780a4eaad71", False],
            ["e3041", "aaac5122e38da3fa74b4957fb", True],
            ["e3042", "t19d39d20d194c780a4eaad71", False],
            ["e3043", "taac5122e38da3fa74b4957fb", False],
            ["e3044", "a35e5116b6a880d95cf624158", True],
            ["e3045", "t35e5116b6a880d95cf624158", False],
            ["e3046", "a498b5251d0cd6ccebd7cfae1", True],
            ["e3047", "aaa679d7f5c4113c8f5f1e539", True],
            ["e3048", "ad2eb5e0584f64fcdc7fd6fc6", True],
            ["e3049", "t498b5251d0cd6ccebd7cfae1", False],
            ["e3050", "taa679d7f5c4113c8f5f1e539", False],
            ["e3051", "td2eb5e0584f64fcdc7fd6fc6", False],
            ["e3052", "af3e5def95356cb63684892c4", True],
            ["e3053", "tf3e5def95356cb63684892c4", False],
            ["e3054", "a2f5abc8d7e12fac9ef146318", True],
            ["e3055", "ac3a4e527223f09d52d93b65e", True],
            ["e3056", "t2f5abc8d7e12fac9ef146318", False],
            ["e3057", "tc3a4e527223f09d52d93b65e", False],
            ["e3061", "a52d4a3a34f765a6c57302118", True],
            ["e3062", "t52d4a3a34f765a6c57302118", False],
            ["e3063", "af8b0aacc81ca07406b48ca90", True],
            ["e3064", "tf8b0aacc81ca07406b48ca90", False],
            ["e3070", "a18f6cf51c1660418bd5cdff4", True],
            ["e3071", "t18f6cf51c1660418bd5cdff4", False],
            ["e3073", "aac546735b53891281d3ef031", True],
            ["e3074", "tac546735b53891281d3ef031", False],
            ["e3076", "a6be8f70c13e1fca55a79ac87", True],
            ["e3077", "t6be8f70c13e1fca55a79ac87", False],
            ["e3079", "ae96e995580680b8d623fd388", False],
            ["e3080", "te96e995580680b8d623fd388", False],
            ["e3081", "u7c43783e9e0ece33ff98eb49", False],
            ["e3082", "u115b4085c752c6f80cbea1a6", False],
            ["e3083", "a3689a253319a8460bf6f9f3e", True],
            ["e3084", "t3689a253319a8460bf6f9f3e", False],
            ["e3103", "a0a1ef54778f4e4626f6d2736", True],
            ["e3105", "t0a1ef54778f4e4626f6d2736", False],
            ["e3111", "a3fa3ca65f8e6f8b500b4deb4", True],
            ["e3112", "t3fa3ca65f8e6f8b500b4deb4", False],
            ["e3113", "aba40a8adfae722797977224e", True],
            ["e3114", "a79f75bab7dc12a9b4d2c413e", True],
            ["e3115", "tba40a8adfae722797977224e", False],
            ["e3116", "t79f75bab7dc12a9b4d2c413e", False],
            ["e3117", "u537b0a1dcbd6cd3aca54b52c", False],
            ["e3118", "u0538cb2afcec685c3d11f96d", False],
            ["e3121", "a2e39b64d98fb8f1954477fa3", True],
            ["e3122", "t2e39b64d98fb8f1954477fa3", False],
            ["e3123", "a23aaaa97ae470b3a428e6e14", True],
            ["e3124", "t23aaaa97ae470b3a428e6e14", False],
            ["e3127", "ua7fa50fc38889c5bd8969286", False],
            ["e3135", "a8d3b2e379e4091ab47322eeb", True],
            ["e3136", "t8d3b2e379e4091ab47322eeb", False],
            ["e3141", "a55cdd24710e151d5597d2afe", True],
            ["e3142", "t55cdd24710e151d5597d2afe", False],
            ["e3146", "a8dfc3bc64472442bfe0043a1", True],
            ["e3147", "t8dfc3bc64472442bfe0043a1", False],
            ["e3149", "a58c07f467735363228fc7729", True],
            ["e3150", "t58c07f467735363228fc7729", False],
            ["e3156", "ae873e3b81627d0adefc3c83d", True],
            ["e3157", "te873e3b81627d0adefc3c83d", False],
            ["e3159", "a3546c142f7c1d6226b495c84", True],
            ["e3160", "t3546c142f7c1d6226b495c84", False],
            ["e3164", "a632d4256b94f1da03a087dd1", True],
            ["e3165", "t632d4256b94f1da03a087dd1", False],
            ["e3167", "u537b0a1dcbd6cd3aca54b52c", False],
            ["e3168", "u1702a2f0631a2c862640b3e6", False],
            ["e3174", "aadd69943c909ad1aaf83db05", True],
            ["e3175", "a03ee9436c0435bc8b4a1c15b", True],
            ["e3176", "tadd69943c909ad1aaf83db05", False],
            ["e3177", "t03ee9436c0435bc8b4a1c15b", False],
            ["e3178", "a8c637e0bce70108fa0c01d7c", True],
            ["e3179", "t8c637e0bce70108fa0c01d7c", False],
            ["e3180", "a0f7dbdae151c369276a99e8c", True],
            ["e3181", "t0f7dbdae151c369276a99e8c", False],
            ["e3192", "a4d0732367542c7ba1f8b5abc", True],
            ["e3193", "t4d0732367542c7ba1f8b5abc", False],
            ["e3195", "a8e5ea80ff1ce5a60f787c8fa", True],
            ["e3196", "t8e5ea80ff1ce5a60f787c8fa", False],
            ["e3201", "a5c694421a5186a1c608d92d7", True],
            ["e3202", "t5c694421a5186a1c608d92d7", False],
            ["e3206", "a4418659b47143a87a412421d", True],
            ["e3207", "t4418659b47143a87a412421d", False],
            ["e3216", "a7cffb8e42c8b944f676c0c24", False],
            ["e3217", "t7cffb8e42c8b944f676c0c24", False],
            ["e3219", "afbc778bc3e83d02cac3829cb", True],
            ["e3220", "tfbc778bc3e83d02cac3829cb", False],
            ["e3221", "a5644947ad7093b3a3ab53625", True],
            ["e3222", "t5644947ad7093b3a3ab53625", False],
            ["e3223", "a6b1d75bd6e8f72973539078d", True],
            ["e3224", "t6b1d75bd6e8f72973539078d", False],
            ["e3225", "a6c0b42f88ddbd1428d895935", False],
            ["e3226", "t6c0b42f88ddbd1428d895935", False],
            ["e3227", "a8ce5c6f612c9ccee1c559b33", True],
            ["e3228", "t8ce5c6f612c9ccee1c559b33", False],
            ["e3229", "aa588bf7fda8b11b20d77c749", True],
            ["e3230", "ta588bf7fda8b11b20d77c749", False],
            ["e3232", "ab4d6edf7a624a87590a6068b", True],
            ["e3233", "a9687aad84672d960ba56dfc1", True],
            ["e3234", "tb4d6edf7a624a87590a6068b", False],
            ["e3235", "t9687aad84672d960ba56dfc1", False],
            ["e3237", "ae960ec1285c6e50770765910", False],
            ["e3238", "te960ec1285c6e50770765910", False],
            ["e3240", "a50da320436eaff4737eaa922", True],
            ["e3241", "t50da320436eaff4737eaa922", False],
            ["e3244", "u5b5dedee32c5bd671f8d930b", False],
            ["e3245", "a84698663378f719afe8c3cd3", True],
            ["e3246", "t84698663378f719afe8c3cd3", False],
            ["e3247", "a368d60d989e282a37a95ff2f", True],
            ["e3248", "t368d60d989e282a37a95ff2f", False],
            ["e3250", "af2d654196e3232f36e0132f7", True],
            ["e3251", "tf2d654196e3232f36e0132f7", False],
            ["e3252", "a19434a2775a670263f992436", True],
            ["e3253", "t19434a2775a670263f992436", False],
            ["e3258", "a93437d6934098a107b34cede", True],
            ["e3259", "t93437d6934098a107b34cede", False],
            ["e3260", "a734aa984db0c3ab6b3d7bc30", True],
            ["e3261", "a3bcecd6e45ab564b36988b1f", True],
            ["e3262", "t734aa984db0c3ab6b3d7bc30", False],
            ["e3263", "t3bcecd6e45ab564b36988b1f", False],
            ["e3271", "a60dc87bd779c48771de1580e", False],
            ["e3272", "t60dc87bd779c48771de1580e", False],
            ["e3273", "aae9fed0db90fffb078b7cb22", True],
            ["e3274", "tae9fed0db90fffb078b7cb22", False],
            ["e3279", "a185593c5dfce37a6b32d6505", True],
            ["e3280", "a6357f008e680024b40dec6b0", True],
            ["e3281", "t185593c5dfce37a6b32d6505", False],
            ["e3282", "t6357f008e680024b40dec6b0", False],
            ["e3284", "a00db2411568cf29012aef2da", True],
            ["e3285", "t00db2411568cf29012aef2da", False],
            ["e3291", "a16d21cb4e97d3055515abd74", True],
            ["e3292", "t16d21cb4e97d3055515abd74", False],
            ["e3298", "ad764ba2db7490edd608305fb", True],
            ["e3299", "td764ba2db7490edd608305fb", False],
            ["e3303", "a9eb382c60c240fb94e8b2d7e", True],
            ["e3304", "t9eb382c60c240fb94e8b2d7e", False],
            ["e3306", "acf0eee4801d9d8a9b7a598ed", True],
            ["e3307", "tcf0eee4801d9d8a9b7a598ed", False],
            ["e3314", "a587e754753782f92a8c8b51f", True],
            ["e3315", "t587e754753782f92a8c8b51f", False],
            ["e3317", "acb73976aeffce5333c4d0772", True],
            ["e3318", "tcb73976aeffce5333c4d0772", False],
            ["e3320", "af5f57275273590cf57d6c9d3", True],
            ["e3321", "tf5f57275273590cf57d6c9d3", False],
            ["e3322", "ad17041a1e072b31b074d51ac", True],
            ["e3323", "a362456bfc4f521c0a6e65d86", True],
            ["e3324", "td17041a1e072b31b074d51ac", False],
            ["e3325", "t362456bfc4f521c0a6e65d86", False],
            ["e3326", "a27144a499d655507d62fdf86", True],
            ["e3327", "t27144a499d655507d62fdf86", False],
            ["e3334", "a632306db8fea64537eb93392", True],
            ["e3335", "t632306db8fea64537eb93392", False],
            ["e3341", "a6484ccfb4797c232b7148fc0", True],
            ["e3342", "t6484ccfb4797c232b7148fc0", False],
            ["e3348", "a0012ab9b70cf65e97c83174c", True],
            ["e3349", "t0012ab9b70cf65e97c83174c", False],
            ["e3353", "a3a9e6404b39ec2fa21b1cb82", True],
            ["e3354", "t3a9e6404b39ec2fa21b1cb82", False],
            ["e3355", "ae6c833e12b47ad7c26f35070", True],
            ["e3356", "te6c833e12b47ad7c26f35070", False],
            ["e3357", "afa22aae02eec1c5e2d07ee4b", True],
            ["e3358", "tfa22aae02eec1c5e2d07ee4b", False],
            ["e3360", "ac3139f8973c910d5d8dc805d", False],
            ["e3361", "tc3139f8973c910d5d8dc805d", False],
            ["e3362", "a3150f5b18f68200c47fe37f7", True],
            ["e3363", "t3150f5b18f68200c47fe37f7", False],
            ["e3364", "ae8a76321aa34765778153b72", True],
            ["e3365", "te8a76321aa34765778153b72", False],
            ["e3367", "afdcfce84450e3c625f4ef94b", True],
            ["e3368", "tfdcfce84450e3c625f4ef94b", False],
            ["e3372", "a70d1552d79eff3fe33ca6ebc", True],
            ["e3373", "a9147ef68a944a7269ad83cdd", True],
            ["e3374", "t70d1552d79eff3fe33ca6ebc", False],
            ["e3375", "t9147ef68a944a7269ad83cdd", False],
            ["e3379", "a4d930b21fdc7b1414c73954b", True],
            ["e3380", "a0f8d9ea8b2e07e9d6a2744d3", True],
            ["e3381", "t4d930b21fdc7b1414c73954b", False],
            ["e3382", "t0f8d9ea8b2e07e9d6a2744d3", False],
            ["e3383", "ab474254d0e0d083cdcfbd872", True],
            ["e3384", "a8d8c88ca12d8e0b53e3a37e7", True],
            ["e3385", "a3982a36ad574144b187eac4f", True],
            ["e3386", "tb474254d0e0d083cdcfbd872", False],
            ["e3387", "t8d8c88ca12d8e0b53e3a37e7", False],
            ["e3388", "t3982a36ad574144b187eac4f", False],
            ["e3390", "ac6e65ddc12281417cce206cc", True],
            ["e3391", "tc6e65ddc12281417cce206cc", False],
            ["e3393", "a90e6f710a58e9bf74c0cfa2f", True],
            ["e3394", "t90e6f710a58e9bf74c0cfa2f", False],
            ["e3398", "a767f9a404d9fbce2f2995816", True],
            ["e3399", "aa0f568cc934da7ed4f59845c", True],
            ["e3400", "t767f9a404d9fbce2f2995816", False],
            ["e3401", "ta0f568cc934da7ed4f59845c", False],
            ["e3402", "a07d3b4cebe28003d2cbe3ebe", True],
            ["e3403", "t07d3b4cebe28003d2cbe3ebe", False],
            ["e3405", "a33ddea92d1c01fc4731a228b", True],
            ["e3406", "t33ddea92d1c01fc4731a228b", False],
            ["e3407", "a233e6a34b8f5da1de613d4f2", True],
            ["e3408", "aa818e74960e5e863622d32b9", True],
            ["e3409", "a0809d478e5661ba462ffcec7", True],
            ["e3410", "a49750367bc5ba5e5bc2c5e27", True],
            ["e3411", "t233e6a34b8f5da1de613d4f2", False],
            ["e3412", "ta818e74960e5e863622d32b9", False],
            ["e3413", "t0809d478e5661ba462ffcec7", False],
            ["e3414", "t49750367bc5ba5e5bc2c5e27", False],
            ["e3416", "aa7525a2f6cd692acc95ee4f7", True],
            ["e3417", "ta7525a2f6cd692acc95ee4f7", False],
            ["e3421", "u5cdcb46ecf9ac118a24d8da7", False],
            ["e3428", "a8ae6241e2a086d74b9b462ca", True],
            ["e3429", "t8ae6241e2a086d74b9b462ca", False],
            ["e3433", "aaf509e9f13751e37abcd9943", True],
            ["e3434", "a30afbf4d813d91bb1ee70aea", True],
            ["e3435", "ab21c29bae11fdb4f5b80a7db", True],
            ["e3436", "taf509e9f13751e37abcd9943", False],
            ["e3437", "t30afbf4d813d91bb1ee70aea", False],
            ["e3438", "tb21c29bae11fdb4f5b80a7db", False],
            ["e3440", "aca03c2ab39c94e5273b27715", True],
            ["e3441", "a8393b809dd1491113e3bdf2f", True],
            ["e3442", "tca03c2ab39c94e5273b27715", False],
            ["e3443", "t8393b809dd1491113e3bdf2f", False],
            ["e3445", "aeaabc4fb3de45eb287a27b4e", True],
            ["e3446", "a2d4bb77a59a5a3c2fa3e2372", True],
            ["e3447", "teaabc4fb3de45eb287a27b4e", False],
            ["e3448", "t2d4bb77a59a5a3c2fa3e2372", False],
            ["e3456", "a667b97fb4f6fcae7d489079c", False],
            ["e3457", "t667b97fb4f6fcae7d489079c", False],
            ["e3458", "ab2c8b5586453122fc5f32e52", True],
            ["e3459", "tb2c8b5586453122fc5f32e52", False],
            ["e3460", "afd100490a83b7e046c213cbe", True],
            ["e3462", "tfd100490a83b7e046c213cbe", False],
            ["e3465", "a064561a9b3db7e34c7d1fcd0", True],
            ["e3466", "a7277a36d20a4d36274e707fe", True],
            ["e3467", "t064561a9b3db7e34c7d1fcd0", False],
            ["e3468", "t7277a36d20a4d36274e707fe", False],
            ["e3470", "afb2b694b376d85f110018be2", True],
            ["e3471", "a607f94617c987f03d5dfb5eb", True],
            ["e3472", "tfb2b694b376d85f110018be2", False],
            ["e3473", "ab55697c1933cc5e6abe2a0ec", True],
            ["e3474", "t607f94617c987f03d5dfb5eb", False],
            ["e3475", "tb55697c1933cc5e6abe2a0ec", False],
            ["e3483", "a943855137fc435edc61fda1a", True],
            ["e3484", "t943855137fc435edc61fda1a", False],
            ["e3486", "a1cd4e178c84a1427f94d6d4f", True],
            ["e3487", "t1cd4e178c84a1427f94d6d4f", False],
            ["e3488", "a7532003c880c35cc95596591", True],
            ["e3489", "t7532003c880c35cc95596591", False],
            ["e3491", "a39cb19e191e503cb6043b026", True],
            ["e3492", "t39cb19e191e503cb6043b026", False],
            ["e3493", "a24d26085809da28a7016e888", True],
            ["e3494", "t24d26085809da28a7016e888", False],
            ["e3498", "afb2bd7b48292c37425e1b1c3", True],
            ["e3499", "aca6a21e43e091ee01d446608", True],
            ["e3500", "tfb2bd7b48292c37425e1b1c3", False],
            ["e3501", "tca6a21e43e091ee01d446608", False],
            ["e3503", "af7b9aec7d95894867c38fe43", True],
            ["e3504", "tf7b9aec7d95894867c38fe43", False],
            ["e3506", "a4bc3371d8cf6aa8e06156e71", True],
            ["e3507", "t4bc3371d8cf6aa8e06156e71", False],
            ["e3511", "a4b4a115847b8daf702738bdb", True],
            ["e3512", "t4b4a115847b8daf702738bdb", False],
            ["e3522", "aada77cd2e4eaec51b1ecd97c", True],
            ["e3523", "tada77cd2e4eaec51b1ecd97c", False],
            ["e3524", "a88e2cec367115355237e6fd6", True],
            ["e3525", "t88e2cec367115355237e6fd6", False],
            ["e3526", "u2efca4629348bb6b9b40744d", False],
            ["e3528", "aa367504891322a3ed979d4f6", True],
            ["e3529", "ta367504891322a3ed979d4f6", False],
            ["e3533", "a1453b371e5858322542e87a9", True],
            ["e3534", "a7df56a685e3206188dc044c8", True],
            ["e3535", "a4445270dd186c30a575b7e55", True],
            ["e3536", "t1453b371e5858322542e87a9", False],
            ["e3537", "t7df56a685e3206188dc044c8", False],
            ["e3538", "t4445270dd186c30a575b7e55", False],
            ["e3540", "acdd09eabf1ac345e5a87e917", True],
            ["e3541", "tcdd09eabf1ac345e5a87e917", False],
            ["e3546", "aa80d417d410cb2b6c95aec9e", True],
            ["e3547", "ta80d417d410cb2b6c95aec9e", False],
            ["e3549", "a4b034f1fe89651ba7be08f34", True],
            ["e3550", "t4b034f1fe89651ba7be08f34", False],
            ["e3557", "a63188f3e3b4055a2288fb302", True],
            ["e3558", "t63188f3e3b4055a2288fb302", False],
            ["e3560", "ad2a109891a8607e8ee3a33ed", True],
            ["e3561", "td2a109891a8607e8ee3a33ed", False],
            ["e3563", "af56002dfba8fa323024f0c70", True],
            ["e3564", "a79b5150908b764d4a82ef833", True],
            ["e3565", "af9d1aa8c09eace5632fe49eb", True],
            ["e3566", "acd98ddbd6b0bc4088cfecbf3", True],
            ["e3567", "tf56002dfba8fa323024f0c70", False],
            ["e3568", "t79b5150908b764d4a82ef833", False],
            ["e3569", "tf9d1aa8c09eace5632fe49eb", False],
            ["e3570", "tcd98ddbd6b0bc4088cfecbf3", False],
            ["e3571", "a5883b223510caa89f4bb9eac", True],
            ["e3572", "t5883b223510caa89f4bb9eac", False],
            ["e3574", "ab5f56e66fefa5a5421d40050", False],
            ["e3575", "tb5f56e66fefa5a5421d40050", False],
            ["e3576", "a45195f64933f3592bffe602d", True],
            ["e3577", "abcb934e58e689a57e0e0f29b", True],
            ["e3578", "a06a97fab7793a068923b7584", True],
            ["e3579", "t45195f64933f3592bffe602d", False],
            ["e3580", "tbcb934e58e689a57e0e0f29b", False],
            ["e3581", "t06a97fab7793a068923b7584", False],
            ["e3583", "aec386f45da07944754999e37", True],
            ["e3584", "ae6e68ebea205804a0fab87cc", True],
            ["e3585", "tec386f45da07944754999e37", False],
            ["e3586", "te6e68ebea205804a0fab87cc", False],
            ["e3588", "a8f5d57b210125faaca3ea9d6", True],
            ["e3589", "t8f5d57b210125faaca3ea9d6", False],
            ["e3593", "a36f057039b3fbc35502333ef", True],
            ["e3594", "t36f057039b3fbc35502333ef", False],
            ["e3596", "a36a6c0d45850ac543d8da3ec", True],
            ["e3597", "t36a6c0d45850ac543d8da3ec", False],
            ["e3598", "a1227c0cd736492d81a4f36d1", True],
            ["e3599", "t1227c0cd736492d81a4f36d1", False],
            ["e3600", "ac249befea00d7a78b42fdd95", True],
            ["e3601", "tc249befea00d7a78b42fdd95", False],
            ["e3603", "a3e5b521887f76ce7ca64bd9f", True],
            ["e3604", "t3e5b521887f76ce7ca64bd9f", False],
            ["e3608", "a8a69bdaad42b5961ff805cb8", True],
            ["e3609", "t8a69bdaad42b5961ff805cb8", False],
            ["e3613", "a18baacea13838f86fa9233b1", True],
            ["e3614", "a360b016150ad87887958ba41", True],
            ["e3615", "t18baacea13838f86fa9233b1", False],
            ["e3616", "t360b016150ad87887958ba41", False],
            ["e3618", "ac978f3226cb79e1185a93386", True],
            ["e3619", "tc978f3226cb79e1185a93386", False],
            ["e3621", "a4e464ef1f9b3f39392ab938e", True],
            ["e3622", "ab3b6d78b5ca4c7bb7561b0d2", True],
            ["e3623", "t4e464ef1f9b3f39392ab938e", False],
            ["e3624", "tb3b6d78b5ca4c7bb7561b0d2", False],
            ["e3628", "a685795d48cf9a19a17fce0cf", True],
            ["e3629", "t685795d48cf9a19a17fce0cf", False],
            ["e3635", "a849b82e7e045ffa7dbdcf79b", False],
            ["e3636", "t849b82e7e045ffa7dbdcf79b", False],
            ["e3638", "a11bd79f96ad0214d1104b6ee", True],
            ["e3639", "t11bd79f96ad0214d1104b6ee", False],
            ["e3641", "a3d7bf89283111786b3e90e60", True],
            ["e3642", "t3d7bf89283111786b3e90e60", False],
            ["e3646", "afcd0faa38fac32bc05080fdf", True],
            ["e3647", "tfcd0faa38fac32bc05080fdf", False],
            ["e3648", "a2088e5decfbd6627efc90f11", True],
            ["e3649", "afd70dd2226b119a4be5c1c58", True],
            ["e3650", "t2088e5decfbd6627efc90f11", False],
            ["e3651", "tfd70dd2226b119a4be5c1c58", False],
            ["e3653", "a2c75ff7b42713768b047316c", True],
            ["e3654", "t2c75ff7b42713768b047316c", False],
            ["e3655", "uf917aae919139350ca4efb4d", False],
            ["e3656", "ua729555bcc25d13d0a145ac6", False],
            ["e3658", "a64932e9c63fe95b212edb619", False],
            ["e3659", "a4e638f3fc51f65b605b7e05b", True],
            ["e3660", "t64932e9c63fe95b212edb619", False],
            ["e3661", "t4e638f3fc51f65b605b7e05b", False],
            ["e3662", "af0cd6cdb36394ca39b7c82ef", True],
            ["e3663", "tf0cd6cdb36394ca39b7c82ef", False],
            ["e3665", "a8be2b383826d812ebd760617", True],
            ["e3666", "t8be2b383826d812ebd760617", False],
            ["e3668", "u545912944a1510c1a3d96e2f", False],
            ["e3670", "afa7eae19e6e202e2188e710e", True],
            ["e3671", "tfa7eae19e6e202e2188e710e", False],
            ["e3672", "ab0a3c6e8fa6f6647a322ebc8", True],
            ["e3673", "tb0a3c6e8fa6f6647a322ebc8", False],
            ["e3679", "a10aa837c06b9a8f8cb4f5b79", True],
            ["e3680", "t10aa837c06b9a8f8cb4f5b79", False],
            ["e3682", "a3e6fe1f33c3a41b4ed2d5426", True],
            ["e3683", "aeb834484c4fa792d6d05f11b", True],
            ["e3684", "t3e6fe1f33c3a41b4ed2d5426", False],
            ["e3685", "teb834484c4fa792d6d05f11b", False],
            ["e3687", "a7d2ef6ef6bcad0e10e2e971f", True],
            ["e3688", "t7d2ef6ef6bcad0e10e2e971f", False],
            ["e3690", "a76e41aa8e1a4e2ad238d90fb", True],
            ["e3691", "t76e41aa8e1a4e2ad238d90fb", False],
            ["e3693", "aa6b2a7d6ea768ec64da84aba", True],
            ["e3694", "ae826d045f523da2f0ab54c82", True],
            ["e3695", "a489e5f44674c0a2e21ce7359", True],
            ["e3696", "ta6b2a7d6ea768ec64da84aba", False],
            ["e3697", "te826d045f523da2f0ab54c82", False],
            ["e3698", "t489e5f44674c0a2e21ce7359", False],
            ["e3700", "ae2fbd8728b2670dee351e35c", True],
            ["e3701", "te2fbd8728b2670dee351e35c", False],
            ["e3702", "a572c17a2becf7431bfae803b", True],
            ["e3703", "t572c17a2becf7431bfae803b", False],
            ["e3704", "aa426ee3b0ef5d50dfb44bafe", True],
            ["e3705", "ta426ee3b0ef5d50dfb44bafe", False],
            ["e3706", "adac61ed7de937ee404cba037", True],
            ["e3707", "a8d3aff1598ae5d73bcb1ac76", True],
            ["e3708", "tdac61ed7de937ee404cba037", False],
            ["e3709", "t8d3aff1598ae5d73bcb1ac76", False],
            ["e3711", "ac655505b464b00b605de48fc", True],
            ["e3712", "a05704b6552b82d2555a811e4", True],
            ["e3713", "ac39397fbdb4283b1a8279a2e", True],
            ["e3714", "tc655505b464b00b605de48fc", False],
            ["e3715", "t05704b6552b82d2555a811e4", False],
            ["e3716", "tc39397fbdb4283b1a8279a2e", False],
            ["e3718", "a7b4a98e138ac1a1e1b2d243e", True],
            ["e3719", "t7b4a98e138ac1a1e1b2d243e", False],
            ["e3721", "a3185780d06779a8dfbc68fad", True],
            ["e3722", "t3185780d06779a8dfbc68fad", False],
            ["e3723", "a85edba649a237a723beacedd", True],
            ["e3724", "t85edba649a237a723beacedd", False],
            ["e3726", "a968047e181f6f8bcbdf1acbc", True],
            ["e3727", "t968047e181f6f8bcbdf1acbc", False],
            ["e3729", "a851d23abcc984f34cca207e9", True],
            ["e3730", "a00d0cca80d50811f5fae67dd", True],
            ["e3731", "t851d23abcc984f34cca207e9", False],
            ["e3732", "t00d0cca80d50811f5fae67dd", False],
            ["e3734", "a6dce51de5e07573fb3a1d4fe", True],
            ["e3735", "t6dce51de5e07573fb3a1d4fe", False],
            ["e3737", "abadc1ad58a18801ba1ec6b7d", True],
            ["e3738", "tbadc1ad58a18801ba1ec6b7d", False],
            ["e3743", "af12d83a9cc1a5987e6ce1647", True],
            ["e3744", "tf12d83a9cc1a5987e6ce1647", False],
            ["e3745", "a7e4b33f72b4333ed35cb97b4", True],
            ["e3746", "t7e4b33f72b4333ed35cb97b4", False],
            ["e3748", "a86c83d57b102706f9f4e01cf", True],
            ["e3749", "t86c83d57b102706f9f4e01cf", False],
            ["e3751", "ad38d529c783b105d7de048ac", True],
            ["e3752", "td38d529c783b105d7de048ac", False],
            ["e3754", "ad0cbea9037a07cdce158b907", True],
            ["e3755", "acf6959def4646b55f87d6893", True],
            ["e3756", "ad6e7ba5848f215f4eef63e78", True],
            ["e3757", "a1d21594ced732e3eb4e92c0c", True],
            ["e3758", "td0cbea9037a07cdce158b907", False],
            ["e3759", "tcf6959def4646b55f87d6893", False],
            ["e3760", "td6e7ba5848f215f4eef63e78", False],
            ["e3761", "t1d21594ced732e3eb4e92c0c", False],
            ["e3763", "aa69045993aa48bb2481c3c30", True],
            ["e3764", "ta69045993aa48bb2481c3c30", False],
            ["e3765", "aceb26abe22b6818dd91836e2", True],
            ["e3766", "a7b65b3ffc313a1de30466ee8", True],
            ["e3767", "a8bd7bf6b612c667685c6f7d3", True],
            ["e3768", "tceb26abe22b6818dd91836e2", False],
            ["e3769", "t7b65b3ffc313a1de30466ee8", False],
            ["e3770", "t8bd7bf6b612c667685c6f7d3", False],
            ["e3774", "a814f68a8be4786b9f799eca8", True],
            ["e3775", "t814f68a8be4786b9f799eca8", False],
            ["e3779", "a01e3113c06921d68b9514d73", True],
            ["e3780", "a24c40960ec12dfc72367ca80", True],
            ["e3781", "ac988288152a303dc878ee73a", True],
            ["e3782", "t01e3113c06921d68b9514d73", False],
            ["e3783", "ab98dd4a9e98cb5ffd06ec57f", True],
            ["e3784", "t24c40960ec12dfc72367ca80", False],
            ["e3785", "tc988288152a303dc878ee73a", False],
            ["e3786", "tb98dd4a9e98cb5ffd06ec57f", False],
            ["e3793", "aaf7b1f40eeb81740fd4cc8c5", True],
            ["e3794", "taf7b1f40eeb81740fd4cc8c5", False],
            ["e3796", "a17ae94524e6b65687e8a79d3", True],
            ["e3797", "t17ae94524e6b65687e8a79d3", False],
            ["e3799", "a01028df44a331451293ae520", True],
            ["e3800", "t01028df44a331451293ae520", False],
            ["e3802", "aa8692cc0904c6aca56b51951", True],
            ["e3803", "ta8692cc0904c6aca56b51951", False],
            ["e3805", "ad1ba624111293af2b86b33de", True],
            ["e3806", "td1ba624111293af2b86b33de", False],
            ["e3808", "a9fc0d05685b2f5e5f742f496", True],
            ["e3809", "t9fc0d05685b2f5e5f742f496", False],
            ["e3811", "a355be38089bae48177a9bf1f", True],
            ["e3812", "t355be38089bae48177a9bf1f", False],
            ["e3814", "aa39c40aa7f696aeccb04423a", True],
            ["e3815", "aa732f5926bd6094faaeff0f0", True],
            ["e3816", "a7719fa82419ea84e2b965d5e", True],
            ["e3817", "ta39c40aa7f696aeccb04423a", False],
            ["e3818", "ta732f5926bd6094faaeff0f0", False],
            ["e3819", "t7719fa82419ea84e2b965d5e", False],
            ["e3821", "ad43b1e3b1d3bf5c7f0eccfaa", True],
            ["e3822", "td43b1e3b1d3bf5c7f0eccfaa", False],
            ["e3824", "acfdc650c1a913623ccb10770", True],
            ["e3825", "tcfdc650c1a913623ccb10770", False],
            ["e3826", "a2273a5ecc87e707398ec7970", True],
            ["e3827", "t2273a5ecc87e707398ec7970", False],
            ["e3829", "a3d12aacd4127c43bf6e85710", False],
            ["e3830", "t3d12aacd4127c43bf6e85710", False],
            ["e3831", "ab0aa4e056a6dcf739435c0d4", True],
            ["e3832", "tb0aa4e056a6dcf739435c0d4", False],
            ["e3834", "a2ac930f4cb6cb5a86a9146ca", True],
            ["e3835", "t2ac930f4cb6cb5a86a9146ca", False],
            ["e3836", "ab55ebf3558d7eebd673cc024", True],
            ["e3837", "a45451fff7d537dfc12b95df4", True],
            ["e3838", "a4a0a84ca987d89f30c795942", True],
            ["e3839", "tb55ebf3558d7eebd673cc024", False],
            ["e3840", "t45451fff7d537dfc12b95df4", False],
            ["e3841", "t4a0a84ca987d89f30c795942", False],
            ["e3843", "a8fe698e7a7b18ea655eec52b", True],
            ["e3844", "t8fe698e7a7b18ea655eec52b", False],
            ["e3846", "a5c005065a5f710f0dfa7da44", True],
            ["e3847", "t5c005065a5f710f0dfa7da44", False],
            ["e3848", "a907893c7b3e6574be050ec0d", True],
            ["e3849", "t907893c7b3e6574be050ec0d", False],
            ["e3850", "af5fb06a8e028a8ec80cb9a9d", True],
            ["e3851", "accb3f0ce93f83ac750c22c3f", True],
            ["e3852", "tf5fb06a8e028a8ec80cb9a9d", False],
            ["e3853", "tccb3f0ce93f83ac750c22c3f", False],
            ["e3855", "ad724471a6b15e455d40c215e", True],
            ["e3856", "td724471a6b15e455d40c215e", False],
            ["e3862", "a7bf08c8009878091858d10a4", True],
            ["e3863", "t7bf08c8009878091858d10a4", False],
            ["e3865", "a2f9c8ff2d863b3c46c717991", True],
            ["e3866", "t2f9c8ff2d863b3c46c717991", False],
            ["e3871", "a46866692afc8a5118f0f6ef1", True],
            ["e3872", "t46866692afc8a5118f0f6ef1", False],
            ["e3873", "a451aa06de97cb89bb802b8b5", True],
            ["e3874", "t451aa06de97cb89bb802b8b5", False],
            ["e3876", "a93f145cb17f4c381cafb4b25", True],
            ["e3877", "t93f145cb17f4c381cafb4b25", False],
            ["e3878", "aca3f9d382b77614ba8d005ec", True],
            ["e3879", "tca3f9d382b77614ba8d005ec", False],
            ["e3881", "a46c199b1f8f761cc720669a5", True],
            ["e3882", "a4c2a0a30c06d10da65eda9fa", True],
            ["e3883", "a104240d43f45992d7c3df531", True],
            ["e3884", "t46c199b1f8f761cc720669a5", False],
            ["e3885", "t4c2a0a30c06d10da65eda9fa", False],
            ["e3886", "t104240d43f45992d7c3df531", False],
            ["e3903", "abf51ed8afbedfc9311e3da6f", False],
            ["e3904", "a6a6902d301f768cf47e50dc0", True],
            ["e3905", "tbf51ed8afbedfc9311e3da6f", False],
            ["e3906", "t6a6902d301f768cf47e50dc0", False],
            ["e3907", "ad7bb197cb8b3ce7f8bbb1d6a", True],
            ["e3908", "td7bb197cb8b3ce7f8bbb1d6a", False],
            ["e3910", "a584e9d490dbf7ba42fba85fb", True],
            ["e3911", "t584e9d490dbf7ba42fba85fb", False],
            ["e3913", "a75d28beaa6cc453016e02696", True],
            ["e3914", "t75d28beaa6cc453016e02696", False],
            ["e3915", "ab6d5e59574cf0755eec344c9", True],
            ["e3916", "tb6d5e59574cf0755eec344c9", False],
            ["e3918", "adee99f4b88e7003e8eb3c71d", True],
            ["e3919", "a1daac5a37ac508f06d26f11c", True],
            ["e3920", "a92e2bec794a20043f69cc8e8", True],
            ["e3921", "tdee99f4b88e7003e8eb3c71d", False],
            ["e3922", "t1daac5a37ac508f06d26f11c", False],
            ["e3923", "t92e2bec794a20043f69cc8e8", False],
            ["e3925", "a3a8f835d107d499b43ed3e54", True],
            ["e3926", "t3a8f835d107d499b43ed3e54", False],
            ["e3927", "adae1bd9785d2d23cd34877f3", True],
            ["e3928", "tdae1bd9785d2d23cd34877f3", False],
            ["e3929", "ac0836b745dead41be595d810", True],
            ["e3930", "a23c131520bd141858496ba8f", True],
            ["e3931", "a7b695c0c3484b3bec0c38169", True],
            ["e3932", "aaf4c49f6e1021fa42a877ef2", True],
            ["e3933", "tc0836b745dead41be595d810", False],
            ["e3934", "t23c131520bd141858496ba8f", False],
            ["e3935", "t7b695c0c3484b3bec0c38169", False],
            ["e3936", "taf4c49f6e1021fa42a877ef2", False],
        ],
    ],
    "20261010T151340Z_bandu_ff0fa2": [
        "oar_rax_26b479ddf5c8a865be13",
        "franka/20261010T151340Z_bandu_ff0fa2/20261010T151340Z_bandu_ff0fa2.tar",
        "73cd147bb196d252efdbe0b7e7da3b25d873be5a7a0a391c26033c7c9bd2bd7f",
        [
            ["e2440", "aace3714e330621752dbd7217", False],
            ["e2441", "tace3714e330621752dbd7217", False],
            ["e2443", "a6c786440e56b16ffabd83d95", False],
            ["e2444", "t6c786440e56b16ffabd83d95", False],
            ["e2445", "ababf5c04448b4612e546eb97", True],
            ["e2446", "tbabf5c04448b4612e546eb97", False],
            ["e2448", "ac545b30cabeb638081a3c3a7", True],
            ["e2449", "tc545b30cabeb638081a3c3a7", False],
            ["e2453", "a987eaa1c7a7cf40240169a0c", True],
            ["e2454", "t987eaa1c7a7cf40240169a0c", False],
            ["e2455", "a4644cd94ad2c214430a4883d", True],
            ["e2456", "t4644cd94ad2c214430a4883d", False],
            ["e2458", "a5050609c474e95e723505f2b", True],
            ["e2459", "t5050609c474e95e723505f2b", False],
            ["e2460", "afbc156e9c69f3bb499db84c9", True],
            ["e2461", "tfbc156e9c69f3bb499db84c9", False],
            ["e2462", "a5c8c37d3ca2ba82b0f87c20f", True],
            ["e2463", "t5c8c37d3ca2ba82b0f87c20f", False],
            ["e2464", "ab8bb2a07665044c5472b4dc9", True],
            ["e2465", "tb8bb2a07665044c5472b4dc9", False],
            ["e2467", "a84ba7afbbf2d9d7035efa8a5", False],
            ["e2468", "t84ba7afbbf2d9d7035efa8a5", False],
            ["e2469", "a418aa0df70a3f4d78bb8e5e2", True],
            ["e2470", "t418aa0df70a3f4d78bb8e5e2", False],
            ["e2474", "a5cbde1b0f359bb67065e4592", True],
            ["e2475", "t5cbde1b0f359bb67065e4592", False],
            ["e2476", "a3ee15746d87188e15e5bb899", True],
            ["e2477", "t3ee15746d87188e15e5bb899", False],
            ["e2478", "a87cca8387353a07c8e2f74c1", True],
            ["e2479", "t87cca8387353a07c8e2f74c1", False],
            ["e2481", "a5a6cf9e4d1abefb61f1e5f07", True],
            ["e2482", "t5a6cf9e4d1abefb61f1e5f07", False],
            ["e2483", "a17d3331c6f0fb3e77b42a93d", True],
            ["e2484", "t17d3331c6f0fb3e77b42a93d", False],
            ["e2485", "a8582e4f8b6e6ea0b0741bd53", True],
            ["e2486", "t8582e4f8b6e6ea0b0741bd53", False],
            ["e2488", "a21bdf82c22936e7a87925275", True],
            ["e2489", "t21bdf82c22936e7a87925275", False],
            ["e2490", "a095c0a151e2ffa12b4e54f4c", True],
            ["e2491", "t095c0a151e2ffa12b4e54f4c", False],
            ["e2492", "a9b2d9d18fa55f35d30c27d41", False],
            ["e2493", "t9b2d9d18fa55f35d30c27d41", False],
            ["e2495", "aaddd2c7146aea089418d2e5c", True],
            ["e2496", "taddd2c7146aea089418d2e5c", False],
            ["e2498", "a639fd94313a5a9838f256647", True],
            ["e2499", "t639fd94313a5a9838f256647", False],
            ["e2500", "a1d3fea55de656f71b8885282", False],
            ["e2501", "t1d3fea55de656f71b8885282", False],
        ],
    ],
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
            or item["success"] is not True
            or item["outcome_tier"] != "success_complete"
        ):
            raise ValueError(f"Bad annotation for {uid}")
        records[uid] = item
    if len(records) != EXPECTED_COUNT:
        raise ValueError("Unexpected annotation count")
    return records


def catalog(annotations):
    if {t[0] for t in TRIALS.values()} != set(annotations):
        raise ValueError("Incomplete labels")
    for key, (uid, archive, sha, events) in TRIALS.items():
        task = key.split("_", 1)[1].rsplit("_", 1)[0]
        yield key, archive.split("/")[0] + "/" + task, (uid, archive, sha, events)


def handle(role, value):
    return role + digest(value.encode())[:24]


def read_session(path, key, events):
    wanted = {e[1] for e in events}
    blocks = {}
    task = None
    with tarfile.open(path) as tar:
        for m in tar:
            if not m.isfile():
                continue
            if m.name == key + "/agent-workspace/TASK.md":
                task = tar.extractfile(m).read().decode().partition("\n")[2].strip()
            if (
                "/claude-home/projects/" not in m.name
                or not m.name.endswith(".jsonl")
                or "/subagents/" in m.name
            ):
                continue
            for line in tar.extractfile(m):
                record = json.loads(line)
                items = (record.get("message") or {}).get("content")
                if isinstance(items, str):
                    items = [dict(type="text", text=items)]
                for b in items or []:
                    kind = b.get("type")
                    if kind == "tool_use":
                        ref = handle("a", b["id"])
                    elif kind == "tool_result":
                        ref = handle("t", b["tool_use_id"])
                    elif kind == "text" and record["type"] == "user":
                        ref = handle("u", b["text"].strip())
                    else:
                        continue
                    if ref in wanted:
                        blocks[ref] = b
    if not task or set(blocks) != wanted:
        raise ValueError(f"{key}: missing {len(wanted - set(blocks))} trial references")
    return task, blocks


def text(value):
    return dict(type="text", text=value)


def output(items):
    if isinstance(items, str):
        return [text(items)]
    body = []
    for b in items or []:
        if b["type"] == "text":
            body.append(text(b["text"]))
        elif b["type"] == "image":
            raw = base64.b64decode(b["source"]["data"], validate=True)
            body.append(dict(type="image", image=frame(raw)))
        else:
            raise ValueError(b["type"])
    return body


def convert_selected(selected, annotations):
    for key, (layout, (uid, archive, sha, events)) in selected.items():
        label = annotations[uid]
        spec = label["trial"]
        task, blocks = read_session(checked(CACHE, archive, sha), key, events)
        messages = [dict(role="user", content=[text(task)])]
        names = {}
        targets = []
        timeline = []
        visual = set()
        receipts = set()
        for event, ref, supervised in events:
            b = blocks[ref]
            timeline.append([len(messages), event])
            if ref[0] == "a":
                name = b["name"]
                names[b["id"]] = name
                if not name.startswith("mcp__robot__") and not (
                    name in ("Read", "Bash") and event in spec["controller_events"]
                ):
                    raise ValueError(event)
                fn = dict(
                    name=name, arguments=json.dumps(b["input"], ensure_ascii=False)
                )
                msg = dict(
                    role="assistant",
                    content="",
                    tool_calls=[dict(type="function", id=b["id"], function=fn)],
                )
                if supervised:
                    result = blocks[handle("t", b["id"])]
                    if not result.get("is_error"):
                        targets.append(len(messages))
            elif ref[0] == "t":
                tid = b["tool_use_id"]
                body = output(b.get("content"))
                if any(item["type"] == "image" for item in body):
                    visual.add(event)
                if not b.get("is_error"):
                    receipts.add(event)
                msg = dict(role="tool", name=names[tid], tool_call_id=tid, content=body)
            else:
                if event not in spec["operator_events"]:
                    raise ValueError(event)
                msg = dict(role="user", content=[text(b["text"])])
            messages.append(msg)
        evidence = label["progress_evidence"]
        if (
            not set(evidence["reviewed_events"]) <= visual
            or not set(evidence["tool_receipts"]) <= receipts
        ):
            raise ValueError("Missing visual or execution evidence: " + key)
        clean = json.dumps(messages, ensure_ascii=False)
        clean = re.sub(
            r"/opt/rax/runtime/sessions/[^/\s]+/agent-workspace", "/workspace", clean
        )
        clean = re.sub(r"/home/[^/\s]+/", "/workspace/", clean)
        clean = re.sub(r"/(?:private/)?tmp/[^/\s]+/", "/scratch/", clean)
        trial = f"{uid}-{spec['start']}-{spec['end']}"
        meta = dict(
            label,
            episode_id=trial,
            source_episode_ref=key,
            source_session_id=uid,
            source_session_outcome="unknown",
            split="eval",
            suite_or_task=layout.split("/")[1],
            layout_id=layout,
            source_timeline=timeline,
            context_fidelity="reconstructed",
            success_evidence=evidence["basis"],
        )
        yield (
            key,
            [dict(uid=trial, messages=json.loads(clean), supervise=targets, meta=meta)],
        )


if __name__ == "__main__":
    main()
