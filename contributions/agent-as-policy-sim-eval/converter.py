"""Agent as Policy simulation traces | Local ShareRUA conversion | CC-BY-4.0
Mengzhao Jia, Yang Lin, Xixin Zhang, Zhihan Zhang and Meng Jiang (University of Notre Dame, UC San Diego and San Diego State University) published the source data. ShareRUA Maintainers (StarVLA Community) selected records, implemented the adapter and validated a sample.
Use original Parquet episode tables, native trace steps and the authors’ observation archives. Counts use Parquet row group metadata. Use --benchmark to restrict conversion to one environment.
Python 3.10+. Install with pip install requests Pillow pyarrow.
Run converter.py --out review for three samples, --all --out data for the capped set.
Use --source-dir PATH to reuse a local author snapshot. --offline prohibits network access.
Keep original terms and attribution. Never execute recorded commands or actions."""

import argparse, csv, hashlib, io, json, os, re, tarfile, shutil
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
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
    ap.add_argument(
        "--benchmark",
        choices=["libero", "robotwin", "vla_arena", "robocasa", "robodojo"],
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
    if args.benchmark:
        selected = {
            k: v for k, v in selected.items() if benchmark(v[1][0]) == args.benchmark
        }
    if args.count_only:
        print("Matching trials:", len(selected))
        return
    if not args.all:
        keys = (
            SAMPLE
            if args.limit <= len(SAMPLE) and set(SAMPLE) <= selected.keys()
            else list(selected)
        )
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


SOURCE = "agent-as-policy-sim"
REV = "0286d531c69037c3a23f25784cc010a58eb20375"
ROOT = "https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-sim/resolve/0286d531c69037c3a23f25784cc010a58eb20375/"
SAMPLE = [
    "libero-collect-v1-01__libero-plus_libero_10_t0_i0-a1",
    "libero-collect-v1-01__libero-plus_libero_10_t1018_i0-a1",
    "libero-collect-v1-01__libero-plus_libero_10_t1167_i0-a1",
]
CAP = 10
EXPECTED_COUNT = 10480
ANNOTATED = False
SUBMISSION = {
    "schema_version": "sharerua.submission.v1",
    "slug": "agent-as-policy-sim-eval",
    "title": "Agent as Policy simulation traces",
    "summary": "Agent as Policy records model interactions with LIBERO variants, RoboCasa, RoboDojo, RoboTwin and VLA-Arena. The source catalog labels 10,480 of 17,399 trials successful. The adapter retains native tools and observations and separates layouts by environment and task. ShareRUA Maintainers curated this evaluation-only adapter.",
    "benchmark_id": "custom_agent_as_policy_sim",
    "contribution_type": "public_dataset_conversion",
    "source_track": "native_agentic",
    "cot_source": "native",
    "dataset_split": "eval",
    "training_eligible": False,
    "contributors": [
        {
            "name": "Mengzhao Jia, Yang Lin, Xixin Zhang, Zhihan Zhang and Meng Jiang",
            "affiliation": "University of Notre Dame, UC San Diego and San Diego State University",
            "role": "Original data",
        },
        {
            "name": "ShareRUA Maintainers",
            "github": "rua-index",
            "affiliation": "StarVLA Community",
            "role": "Curation, conversion and validation",
        },
    ],
    "hf_dataset_id": "shareRUA/agent-as-policy-sim-eval",
    "source_dataset_url": "https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-sim/tree/0286d531c69037c3a23f25784cc010a58eb20375",
    "license": "CC-BY-4.0",
    "holdout_verified": True,
    "holdout_statement": "All source splits and actor windows are assigned to eval. No training export. Selection by outcome and prior model exposure preclude independent benchmark estimates.",
    "dataset_meta": {
        "data_origin": "public_dataset_conversion",
        "rollout_method": "agent-as-policy-sim-eval",
        "cot_pattern": "tool_use_trace",
        "execution_paradigm": "hybrid",
        "trace_fidelity": "offline_converted",
        "success_filter": "success_only",
        "declared_total_episodes": 10480,
        "environment": "simulation",
        "policy_or_agent": "Agent as Policy",
        "task_families": ["LIBERO", "RoboCasa", "RoboDojo", "RoboTwin", "VLA-Arena"],
        "source_attribution": "Mengzhao Jia, Yang Lin, Xixin Zhang, Zhihan Zhang and Meng Jiang (University of Notre Dame, UC San Diego and San Diego State University) published the source data. ShareRUA Maintainers (StarVLA Community) selected records, implemented the adapter and validated a sample.",
        "source_dataset_name": "Agent-as-Policy/agent-as-policy-sim",
        "source_revision": "0286d531c69037c3a23f25784cc010a58eb20375",
        "source_project": "https://agent-as-policy-2026.github.io/",
        "upstream_hf_dataset_id": "Agent-as-Policy/agent-as-policy-sim",
        "upstream_hf_revision": "0286d531c69037c3a23f25784cc010a58eb20375",
        "upstream_source_url": "https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-sim/tree/0286d531c69037c3a23f25784cc010a58eb20375",
        "notes": "Review covers LIBERO-Plus. Original collect, eval and evaluated records remain isolated from training. The authors apply CC BY 4.0 to their annotations and tables. Rendered images, crops and recordings remain subject to the individual environment and asset terms. Model output terms also apply. Use --benchmark to restrict downloads to an environment you can use. All 10,480 successful episodes fit the cap across 7,641 layouts. The physical contract covers the sample. The shareRUA repository hosts scripts and metadata only.",
    },
}
CONTRACT = {
    "schema_version": "sharerua.contract.v1",
    "embodiment": "Single-arm LIBERO-Plus robot in the review subset",
    "execution_paradigm": "hybrid",
    "scope": "Review covers LIBERO-Plus. Original collect, eval and evaluated records remain isolated from training. The authors apply CC BY 4.0 to their annotations and tables. Rendered images, crops and recordings remain subject to the individual environment and asset terms. Model output terms also apply. Use --benchmark to restrict downloads to an environment you can use.",
    "cameras": [
        {"id": "front", "role": "external"},
        {"id": "right_wrist", "role": "eye_in_hand"},
    ],
    "state_spec": {
        "coordinate_frame": "right arm base in review sample",
        "notes": "Measured TCP position in metres, quaternion wxyz and pad gap in mm. X forward, Y left, Z up. Image query tools may return overlays.",
        "fields": [
            {
                "name": "eef_pose",
                "unit": "m, wxyz",
                "description": "Measured TCP position in metres, quaternion wxyz and pad gap in mm. X forward, Y left, Z up. Image query tools may return overlays.",
            }
        ],
    },
    "action_spec": {
        "coordinate_frame": "right arm base in review sample",
        "control_mode": "agent_tool_calls",
        "fields": [],
        "notes": "The sample uses run, measure and exec. Rotation options may be specified in degrees or as quaternions. The gripper accepts named operations and target width in mm. Refer to each episode for its own controller, camera order and units.",
        "interface": "Variable-length programs and tool arguments. No fixed numeric action dimension.",
    },
    "runtime_spec": {
        "action_granularity": "mixed",
        "active_vision_tools": True,
        "helper_api_doc": "The sample uses run, measure and exec. Rotation options may be specified in degrees or as quaternions. The gripper accepts named operations and target width in mm. Refer to each episode for its own controller, camera order and units.",
    },
}
TABLES = {
    "episodes/episodes-s0-0000.parquet": [
        9299061,
        114646,
        "e5dd84489412e00513fd5a8c96ab3ecd171a0dc7729eb7fe31765d3aaaf8264f",
        "922eb6907011a0afd73d74e02dd3c4f9e0963b925776d03c137a8c4f44cb8834",
    ],
    "episodes/episodes-s0-0001.parquet": [
        10534806,
        115245,
        "836780084d5ddf5f779502514ec46597e04f6744b15d58027aa2e570fff7397d",
        "3e95faf9c1a682f2f8c92f476af68ab7cb4a183762432ebf5b222021bd2234ba",
    ],
    "episodes/episodes-s0-0002.parquet": [
        9899731,
        115442,
        "7feccfe3eba3946d5e17e69de0c9b96166d75324f6a53234edc631182ee3ad35",
        "9f7296bb47c9bdb7a3f826e2d2b06075cd2da857aaea7bf324321a975b6d4f4d",
    ],
    "episodes/episodes-s0-0003.parquet": [
        10360088,
        114727,
        "f0f041e4aa788045700c65602de791ab6526bb9ba3eed7b7a28e3964add344ec",
        "0d3c770e56694c1e58278409a46f44eb7cb8a473469d9b0fba1466c63f575efa",
    ],
    "episodes/episodes-s0-0004.parquet": [
        8278865,
        115097,
        "faeab9dd3deda54756195bd6546fc0f9893dc98edbc5f22c4f70815219cbe024",
        "a48d1f4862aa8684d722f250452f42759b968cadf78f1423792f650efabc14b3",
    ],
    "episodes/episodes-s0-0005.parquet": [
        10493154,
        115100,
        "f28b765b71e81adf7487e4a8bb74ef3ccff522923b848582746c395649eca668",
        "bba32711a3da76e1eef4c2533c7e7aa705edda4272ccfe0a619fe12ae5177669",
    ],
    "episodes/episodes-s0-0006.parquet": [
        11068135,
        114941,
        "477a2d31de1e7d44596f80a8f8418f7a8e97fcbfa450ff7af2b80b320c7493fb",
        "d87bbb56103353dc569f3eccd107536c391babd83829aac005b7553eec653a81",
    ],
    "episodes/episodes-s0-0007.parquet": [
        9500837,
        115227,
        "b1adc075867ab1a495f7b2356f2c5d5e0b45ed62b53c695ec63ec04465e4a2ed",
        "6080a7d4aad3f88311c66415630ab06e13820d921b0566df6136bc90d18082e6",
    ],
    "episodes/episodes-s0-0008.parquet": [
        9436419,
        114913,
        "2a881738ac38fdd2ba472361d9ef136dce978c1d50eab21baec5dcbd293fc143",
        "93f053c21958d2e0645180ed31e42b300d516d5460da99f7951bd7c51f26fae1",
    ],
    "episodes/episodes-s0-0009.parquet": [
        10163795,
        115030,
        "e549a24a7cbe5e3d3196d2406a2d7c551151ffcd32d0db0aa5f6bbe9f4143e55",
        "c87c2f1117ef322f18080ebfa5202ff548f1bf6e1bd7c593439f4cc87d767a4f",
    ],
    "episodes/episodes-s0-0010.parquet": [
        10068422,
        115309,
        "a39eac4e72eeccaa3722ccd777384da34835a990373143e5f2b500b081bb2400",
        "410e479831cab9de8a6cb36b381556233a53d6fa6f79c05c343098eb7d2aa548",
    ],
    "episodes/episodes-s0-0011.parquet": [
        10415138,
        114870,
        "4b932a87959483f17d4d5d77823ce90d2847aa7db51efd85a25bf551401db765",
        "8d6c841cb42dfb1af3c15a900d1342a8797209c2c44853a306076f2c1a1aba63",
    ],
    "episodes/episodes-s0-0012.parquet": [
        9291713,
        115455,
        "bd3f26b572e544a2a50b6d78e0af070b9348e8ffd2b8ddd93f4a4f94ac6eb5ea",
        "012d3cc03a7898217e9006adc32be1b73d6066f7ed51422c91e59f8d2d906c7a",
    ],
    "episodes/episodes-s0-0013.parquet": [
        10634428,
        115096,
        "c1a0bb80cd4faa7f449c7d539bba1238f3706f1a3cd973b2597d0f82a2fdce3e",
        "946c7e2a222d856e5043b9233fae9f33089461b3a946e851c75a046c09c1420e",
    ],
    "episodes/episodes-s0-0014.parquet": [
        10995715,
        114872,
        "034ab191925ec4b666c8697fa97ad960268fb49da59e446acb769dc6ee99dd27",
        "be45dfe6a3f7e2ae6a5a310dc78cdcd3aa396ceb11e6e4deeadfe259f25e4a48",
    ],
    "episodes/episodes-s0-0015.parquet": [
        8326710,
        115203,
        "32ed963d9cc31b1ae77d86356c3ee604d0231b2fe2af3771b4916bf3f7139de6",
        "653216b8dcf5f367cf5ff89985181fc2cf8d1d4bd9f42f617c35edd3561c05d2",
    ],
    "episodes/episodes-s0-0016.parquet": [
        9994148,
        114786,
        "6f45e56ceb6473ae526233fcd74915d0e98e8bfd392064fbf89e862fcefdead9",
        "45ce590bb3342de63b1c7156f3f7de77fcf0a067367a42fbb1abf6c65065f5b4",
    ],
    "episodes/episodes-s0-0017.parquet": [
        10066703,
        114921,
        "17ce7b92b67394562199190cfc94d4944734060ef5c7cb3f071789c7ca706b7f",
        "5175f9bbfa39bc446f4cd1378acb7ad69d5b1e41b591376a4f5f0077c35b1740",
    ],
    "episodes/episodes-s0-0018.parquet": [
        9776361,
        115141,
        "7c7a96a415c4e4b20d187ef0a98faae5c301acba6f998fb5c157db610db067c1",
        "5538558037fb8efbef36881230ed91ac8814acebd70672cc013c6d8f326458a5",
    ],
    "episodes/episodes-s0-0019.parquet": [
        10210115,
        114697,
        "f00bc8b9980a141f367b6d90c10448a90063c38feb7eeccd0906b3fc6e224554",
        "f17d741e03d73fe92eb9110e657cf5af50c648ec234bf078c3f449b5a2c98b03",
    ],
    "episodes/episodes-s0-0020.parquet": [
        9680531,
        115347,
        "60513e0b5a23bfd23eb485efd31aa7bdcbb6f713f3d02308e92e710a81c017e5",
        "842bbace354463337ac32c5dd2e60251ef5d53ea5f805ea8ab2fcd1a6dd00b3b",
    ],
    "episodes/episodes-s0-0021.parquet": [
        9748161,
        115006,
        "f49fa0ebf151af15367ed4ad8c6d86ca04d7f21e68470c6ff6e5879c14b6c389",
        "7c8ad6ae1849acb3e90ae5b61fda8958c39740383044757fc3978686945b928d",
    ],
    "episodes/episodes-s0-0022.parquet": [
        11206139,
        115079,
        "51697fcde90d4f56bb3b5965d79956b77181909c12fee4c2bddcd54ed1c54e9a",
        "82a43e32da718e5e8af885600bd0520fa7b7ce0c803ba85248b05ccbca629b4e",
    ],
    "episodes/episodes-s0-0023.parquet": [
        8804490,
        115188,
        "3abde8b88bc88ea04bd50caae1b1c7531a833c2ea1b4e04678f1619195d659d3",
        "647f87ad481cf8a52f59e6c10384ecfb3c4ac1ee67ca2e918fe9368c28834409",
    ],
    "episodes/episodes-s0-0024.parquet": [
        9210084,
        114668,
        "7c483f0ac1a7d3fdfbcd53a033dfbf63973c6a9228de81744a830095a33f91ef",
        "db7c4b45445ca995513340f68884596bb95382c46d038f7ea68110c6578088cf",
    ],
    "episodes/episodes-s0-0025.parquet": [
        10287021,
        115194,
        "4900b5ff6c7f6d1028c2fc886da12d4d4464de62ad83d34cd6a3d251b99ad23e",
        "20708239c450f7f29e4fd777ed694b9c75117332b882b80d7f0146b6b10f657b",
    ],
    "episodes/episodes-s0-0026.parquet": [
        9225748,
        115067,
        "78d0dc4c9b6cda04a80ad8b757e235d01868fda97de4a156a8f561dccb9a8c55",
        "ce9b4c05ce6ffe4fae9ac3630b781535fce07262336d6bfc76daa0efbb5e8840",
    ],
    "episodes/episodes-s0-0027.parquet": [
        10656422,
        114863,
        "4ef5f4d9256b3558b354b4b2ead65d1b326bf3fa1b6990ab42c8ddf2f1f2bf75",
        "43e93959d4c387c6e9c86bffe4bd1a5fc4c479feb842c954dc9dbc1e2c19afcd",
    ],
    "episodes/episodes-s0-0028.parquet": [
        9903759,
        115221,
        "935bdd142ca6d89b7bc960b5288f1df270317f1233da525bce0cc02043405227",
        "7d77e1fbc4ab3e290ba60fdc19ac8ed8dec7ec7ec5d41c06b717fe940978bffb",
    ],
    "episodes/episodes-s0-0029.parquet": [
        9199016,
        114905,
        "1cce21c018908890a9b6b7c36703938b892341da24ec750ab3a21762eb045786",
        "113c54bd55b77339d78891809e2a9bca4d2d13dcc46ccc6ae24cd232fda6a738",
    ],
    "episodes/episodes-s0-0030.parquet": [
        11098663,
        114898,
        "ca9ae35e9a6ae86d252763a0f31b40534136f2d7666121ed2e3d1a6f9b89517c",
        "01ccf3d2c5c0751d43d13fe0eaf4216f5c07671aaae18d804562e6ab19e22935",
    ],
    "episodes/episodes-s0-0031.parquet": [
        8503532,
        115288,
        "52e23d66d47760a127c7f76e4785405b10343927efc004234a438dc3f0026fd5",
        "11433fb2427839853d948570a71d6b655b70730dfe93105f2c43e8f95a802653",
    ],
    "episodes/episodes-s0-0032.parquet": [
        9925893,
        114951,
        "1ab502211b5b5e96444c118981b891b4e288a9e19b2b4b2d7ce582787667126e",
        "c0da23741820781767e695954475904e8dd5dc5b004dd68f45308b8eff62b5e4",
    ],
    "episodes/episodes-s0-0033.parquet": [
        10893841,
        115207,
        "eeff3efb4759e5a4747086adfdf7f8a4431ded9ae800453b5730f8cde8db40e8",
        "3e1d670f046b48793df60277af906ed6f989d8a5aa95f5d467654a357337d99c",
    ],
    "episodes/episodes-s0-0034.parquet": [
        8856752,
        115118,
        "8efc9caece8b183272ebd4d6ab457b8f76e888130567ce34807fe61ba8263197",
        "1247e0e32c3f31fd4e2f30f446bfa025cd06016fcfad11f1b0484eea49a96fdc",
    ],
    "episodes/episodes-s0-0035.parquet": [
        9599328,
        114681,
        "acb616c8228fafab86eca294ed2980aeddc088ecf8053fbdb494416b59e943c5",
        "0d68de43f54f0cc7c8a8e80127b8db118dc86ed9f25d04866b4e5e4e81526e8c",
    ],
    "episodes/episodes-s0-0036.parquet": [
        10192285,
        115248,
        "35cc5b7f7c6ade46ca7336fa62bc75b52f5aa26b598d9b5a2310e227cc2b3b9e",
        "badb594f35dc74612866e317d46a922dd3c243ee8d05ac1dada64981d370fab3",
    ],
    "episodes/episodes-s0-0037.parquet": [
        10016682,
        115405,
        "053e0b08c933119dca17dddc826be08ed253721e195b5fbf91552bee7f80c491",
        "0dc766c228b25890745230f89ee30e14cf7cd64e2d088cd5d011a9713bce5c90",
    ],
    "episodes/episodes-s0-0038.parquet": [
        10454646,
        114671,
        "702d71c8c06fb7d836a6556c3ffb1168218c35ae4b132307c73ba52aaed0b8ba",
        "f1d6871853b49b8cb5ab2ff1ec7601c29b13b7e9bfbf39eadaa460a247169e2d",
    ],
    "episodes/episodes-s0-0039.parquet": [
        8072005,
        115096,
        "c0b1a8696b9a89f72b9f97509f452634f968f4b6df42b85a75d7d76741032e24",
        "a7aba7c37806f8c8b9b0d1b53d4e52b71ea225af5b2b8f3b4952e63b3f70898f",
    ],
    "episodes/episodes-s0-0040.parquet": [
        9520783,
        114969,
        "f1f166325714108c4ff7675df883513ad85dbe5d051c553d732708bf89ed0a1e",
        "ca4096cb83baf76b128a6d0d9ed79a89dc60390380603025ee3055958c6ac9fb",
    ],
    "episodes/episodes-s0-0041.parquet": [
        10877494,
        114890,
        "369e92c7d20278d6009eca5ed5b0ac7631dba02b0021fe9f746522e349e6e9bb",
        "03e57f300be7b64dc666044a9db617bcd55d1b4525bd0f10e65b857626dbcac7",
    ],
    "episodes/episodes-s0-0042.parquet": [
        8827752,
        115271,
        "6ad0995d1335335fd58cbadc40139ef27a3456fab571a37cbff3569051454221",
        "224af2304b89db66a94226d9924c15d027d811e0625ef95150d2bad401e9ae35",
    ],
    "episodes/episodes-s0-0043.parquet": [
        10135460,
        114879,
        "0b105e4d98c5f8c7d19714eef4ecacfc3312b2a61f5301dd6f7ab67cb655359e",
        "98e9c62ccb979e71506228206b111bece8f6c898912e637d35609aa98b5cbeff",
    ],
    "episodes/episodes-s0-0044.parquet": [
        9048081,
        114957,
        "fecab3772c723610769f35891cbc6bb435afa6524c9abd44f77286b33b1a13a3",
        "937f92a0a2d9928fc68f90b32904c2f6b2bdeb19eccae76bd9fab0a4d2da9d7a",
    ],
    "episodes/episodes-s0-0045.parquet": [
        9793396,
        115270,
        "0d1964fbad7912a1bdbb30ef52f4cfd0918d24489a3428b6978c35e335020386",
        "e41e4345a2a243d23f3b5e73684d9a73ba7c296f6e67e6ae89d59794da5a7233",
    ],
    "episodes/episodes-s0-0046.parquet": [
        10565930,
        114876,
        "cf36e7e28079066e933925f8e3f6b7d9eac8482d7b15b1d551883f6817541cc2",
        "59e3d319ea019b2c3170749dc8362e79b1761bd9af29dafc8dcadb9be1cbd9e8",
    ],
    "episodes/episodes-s0-0047.parquet": [
        8708852,
        115348,
        "be2a358b5813737132bf33ec4c703ea05d40ca2ff5ca8f3208d8c0ba4399ce1f",
        "b1bab208f8295111ea56ca1d728fd655e1219d09d09512516ef3debbaedb274a",
    ],
    "episodes/episodes-s0-0048.parquet": [
        9974032,
        114983,
        "d6725e7f16f9f4f6d96477593c820a130fa754a4c1e92b93dcb57d0844f8d557",
        "de1d537f0a27fce90af217ca5d7a99dc63abe443fc226577257c30879619163c",
    ],
    "episodes/episodes-s0-0049.parquet": [
        10301292,
        114851,
        "3c1f1e486077b31cd69fd1c8d456ab5e6f793610c8b443cfddbab626a7018835",
        "60c8be2be62af15d700c066db4ec62ed7f8d0be5718ce2f78b3f9b99f370ca1d",
    ],
    "episodes/episodes-s0-0050.parquet": [
        8735331,
        115245,
        "c276d26eb5e468da802685dd08a3df9ea0af7ccb3641061cbb10d854b2ff60e2",
        "a57aad728ede5e4b68d8036477233550deb13f11ac212c059f478124274a2acd",
    ],
    "episodes/episodes-s0-0051.parquet": [
        10010023,
        114825,
        "5d40ec8a0e36c1ec69b874e2ce5c67a25fbf221dfc3ca9869021dc7309bb0dfe",
        "3c039effa770a6241a99d3594ec4431cde98aed183c385ba1d4e535e82bec81e",
    ],
    "episodes/episodes-s0-0052.parquet": [
        9607055,
        114868,
        "15360d9ce15fc3baf448add630934f07533f3482f60c0bac9986c8b3aa9deac7",
        "15bc5821e6b40c310b8369a1ecbfb8ab337e0880eb6458919cfd350fcb80d7db",
    ],
    "episodes/episodes-s0-0053.parquet": [
        9004343,
        115144,
        "f4c8793b4cd687ec1ce824b1bbcee22c753f3214ee660e54959b5f14d9f1159f",
        "15e0131553f3e0bc722893e6a02d0cac3535830048eec7d4bffe883e4b9a7e14",
    ],
    "episodes/episodes-s0-0054.parquet": [
        10013093,
        114823,
        "f15cff2fa7386f10151a3f21139af70063a0b1d92d198b182a94b550196b10cd",
        "d8f367ef3cd1a84cb3abe324e8ed675d070118c27c03cfa7e2f6a90f94f5b215",
    ],
    "episodes/episodes-s0-0055.parquet": [
        9316970,
        115294,
        "1c8f32675b18c9fe09c84251e3d81b06b139fa822daf724b4c41f6d128ab3c0e",
        "f4bf362c57291a95ffbaf8d069130b3c80ab9298ee5fe7d6bfba76de1a5bda31",
    ],
    "episodes/episodes-s0-0056.parquet": [
        9501943,
        115003,
        "f14d41a032b5796960372c5dd105f5718a36a0b0ddb3eea435ee42ff0fc2bb4c",
        "1d1f268c32f454cb4e8e2e76bd31e54682785044cd2ff8f6b7910df24cb3545f",
    ],
    "episodes/episodes-s0-0057.parquet": [
        11269560,
        115001,
        "5ef2a850391e10afaa9039a184cddf3a2ec88a6c3a157bac442a4a2ffd717859",
        "41f51e033c5663bd8d33f325c4949d7b745d0ee62fef437aa8c395df4207e73b",
    ],
    "episodes/episodes-s0-0058.parquet": [
        8280875,
        115264,
        "fadc035a53292f73782e899d3f1dc8769f031ad123f91901d3707641b032293b",
        "12237c2585c021cfbf570b15a486bcd49345657e8a9d881f76a912c9fe44b4e8",
    ],
    "episodes/episodes-s0-0059.parquet": [
        10173945,
        114709,
        "c153bcb442be11ad39843f43794e7a39aaeb3cc921196e427830771150c64353",
        "ff9adab4f8deb3fe25e85259ecd6a0f1815156ddcf1f5fd1ad0525da942f0353",
    ],
    "episodes/episodes-s0-0060.parquet": [
        11452387,
        115146,
        "d56d4abd3034dfdbe37e37174c36a1bf798ceb9317580c6a2afe38393b87a970",
        "f18c2f189a4503c5db8b3fc56dc438cdd88829c8909cfc74632b849800461645",
    ],
    "episodes/episodes-s0-0061.parquet": [
        8851329,
        114985,
        "a7efc2575e975183f0aca3b1bc0a91141a2f0160f005dcf66fbd2c9496302fd3",
        "7aacac26e664da470d50e8e027652aa1daa8c95cc4df763cbf090629aef74dfc",
    ],
    "episodes/episodes-s0-0062.parquet": [
        9809317,
        114743,
        "5bcc4bd6d52659fefbe3a773c5483864150a1f6788845a34beab1aa6e9c1f7b1",
        "e22e7253796a6f11f5f060bf4b1a9850c972723c924f09f42f1589b9686b5a66",
    ],
    "episodes/episodes-s0-0063.parquet": [
        9622332,
        115296,
        "059415d2ca1767775f20fc34ee87eae08a6f960f3c0e69f4a9b041d8d173b5d7",
        "f864c101869c00f252e488bc0b5139c876c27a7feab6b4bb1eaaedf884874696",
    ],
    "episodes/episodes-s0-0064.parquet": [
        10622725,
        115428,
        "a1ae4118f9d755ad7f0314b074e7a56cd551ad61df8c09dd95cbd5e5218f6da5",
        "d85fcc14c1596f85ad3c640b4f060cb86b19ab87e38c29c4562d19fc89a74cc4",
    ],
    "episodes/episodes-s0-0065.parquet": [
        10890358,
        114927,
        "f743eec6d3ce366bb5fa22b59c9f8af15b9803b6f6d0c72b0c54e5cfc4deae1a",
        "c645489885fe1ae16707e1114a2bcf5f606c705ea65d666a0ac0699e77c2e010",
    ],
    "episodes/episodes-s0-0066.parquet": [
        8153969,
        115030,
        "996a7069a9ddbd02a394d213666696d3bacae823dc24febdec3a5d2e2d3f887d",
        "12eeefa251b004e1c9a2b671cebc56977a00eacd4e7dd58881f1e39e5f6fdda3",
    ],
    "episodes/episodes-s0-0067.parquet": [
        9836736,
        114858,
        "a8d3d7591867c0d24f779cade1d58a5a5627d39f8a8f3d10ff897c66c03bb309",
        "458daff8346a3dd2d340b3483eaaa97d83fc851c2c34199b2b3e1cb11f5ff016",
    ],
    "episodes/episodes-s0-0068.parquet": [
        8764996,
        114642,
        "dda6f90b85207160a213370a319587aa92d315ca6195b83a117f578e0a2a0104",
        "d194f49386b93fd68611aee2472009baa1b06ca4c4dc010b72782fbffc39b75a",
    ],
    "episodes/episodes-s0-0069.parquet": [
        9214466,
        114706,
        "4ae800ec883515a44943862ac57a372d5d1908f79e25d0f162dd877497a802b4",
        "d75af44dba12bd2876d68bc0dde21ee77d19eb78a33941d1600716a768a0d1ab",
    ],
    "episodes/episodes-s0-0070.parquet": [
        8683286,
        114445,
        "9319027c360acb8ce40adb554c94cc8d13eb22ce2c3039607814b6a5a3d5c1e2",
        "ee698b5b32a962426af67a80de528978bd61d3542d271fb533b652149a7f0e49",
    ],
    "episodes/episodes-s0-0071.parquet": [
        8380969,
        114650,
        "f9181e6a02596b2b134fb99d37e4d7e64c0bb741a307aa6d82bf60d0373025eb",
        "1cc36599a4b0d6990231102dddc1313f9461b9155a05985b9c649a36e9aacbf2",
    ],
    "episodes/episodes-s0-0072.parquet": [
        9407797,
        114826,
        "c4fad1b460a6efb568e45e045cde0985bfd341ec0163c6401e635b0f51a44555",
        "c2e904660d8f3bfbda76b6fc3ac9ddd245da11be47cc5e7b893e2bb616e89f81",
    ],
    "episodes/episodes-s0-0073.parquet": [
        8701970,
        114530,
        "dad42ec41bf130f0c2fcc1336c2e15928304ab54eb25de1a59a3157f3fa4fbb1",
        "0cadec8cd20668fca3f8b01cc021a8cc926cd5bb92e678bce5252146fec353fb",
    ],
    "episodes/episodes-s0-0074.parquet": [
        9150056,
        114676,
        "773fd92f9f1d591923181b1a7fefa941cd9f252d8f0a078197b09c0d543ae6af",
        "2f633ad2841c456b440d5b0e7f967326e5cccca31fdc55923b091e6df1c31cf6",
    ],
    "episodes/episodes-s0-0075.parquet": [
        8830307,
        114745,
        "c611a5c2b6bed5d4d6d347ecde0eea5b02659e717a94464035edd7548551bb4b",
        "cdf9b370b1eb41c133c9af1b610d3c853a6971163c66ebe3d6e15a4042074c76",
    ],
    "episodes/episodes-s0-0076.parquet": [
        9011497,
        114553,
        "8b8cb67d5c723dc717a117b269451080392105d747501298990c2fa210b4a2d7",
        "59a65e74649c2e57b462ee2c27296085701c8864b0c758bc3cdd7fa9a55b336c",
    ],
    "episodes/episodes-s0-0077.parquet": [
        7956559,
        114629,
        "3a4d7029e8da67f17f6cb74832cc59effafcc33c1c0b44c70caf0eec58206256",
        "bea178087bdfc2e9fbeb4de80a1661d18a17f36122b12323c48a640a063729b2",
    ],
    "episodes/episodes-s0-0078.parquet": [
        8446061,
        114750,
        "d3ea9965e2a8ba7cea24c1bdd5f3d6cadf7d6bb2700b12c340a6af842f0bd772",
        "6772f62787ab43e729eb2e203ba370e2fddad111307998473990ee157e226e81",
    ],
    "episodes/episodes-s0-0079.parquet": [
        9392339,
        114597,
        "0e892d23154a298676c2e553e8f93e0bcf17b90e9691fbd58d9631cf453cff85",
        "870124ead7ef22f043b09ad3682b4965e2616d63d3730b417c04bdca8c7bf811",
    ],
    "episodes/episodes-s0-0080.parquet": [
        8991801,
        114643,
        "54fa88022ac2bea30da7598febc0816a7417b940b92711106af10bf4a9eb81eb",
        "a80d939c5708d0510c4e71d5a01cb1807d15a3dd926ab7747469e82ae406784f",
    ],
    "episodes/episodes-s0-0081.parquet": [
        8813217,
        114919,
        "9ef8997546517cccfd7982077d490eeaa8c0b8237a301d9a89822733d6096223",
        "c638ef6f99bb58794c9c89f1593db50f2c5f7a2dedec388df0f89e536d69c8c6",
    ],
    "episodes/episodes-s0-0082.parquet": [
        9501704,
        114596,
        "a2b5e22672c561b77b901b7515305c1f3b85d42fde9a40bc960ca73824f91a72",
        "f2ec301f9666273d904ddecb93ba8f39b2f9da0c149f0b4175c52f6f8cb6a5c4",
    ],
    "episodes/episodes-s0-0083.parquet": [
        8864252,
        114711,
        "9cdd1905fbf1a8dcb4377408e4f2522272e67710eee95ac655927104bc59c5da",
        "a3cbb17ab62deff5da6366f1bda9fab050ae7999b5543ecd88287e82e22e49cc",
    ],
    "episodes/episodes-s0-0084.parquet": [
        8095726,
        114552,
        "bef749e57a4f9e75975f7ae0ca090fb999092105b9a47b93ab11784bf9fada03",
        "a6c6f087c6c46d4e3de7cf1f07f206ada11197b24b00ffa44e063fb8035667c5",
    ],
    "episodes/episodes-s0-0085.parquet": [
        9237531,
        114703,
        "a8df8f32195c1b9a4a284cba9c9d894c4bfff553aab279c66652e727298bf96b",
        "64fa56ee38a83973408c1caeb1ee05135ece5113b1f009c137b354b5e2151284",
    ],
    "episodes/episodes-s0-0086.parquet": [
        8720684,
        114546,
        "d65d7624d8a0aae4c99b4524786ce715f555d493c5eea58ca8421ad414423148",
        "58d4fd6380798bd11a28ffc5c90fcc417f4a6b3d834be4e13d09b34641c3997c",
    ],
    "episodes/episodes-s0-0087.parquet": [
        8498357,
        114589,
        "fb1e5c9be4d073b179991cc8e45bceb107206b15a9b97613a8ee2eca4acc5ea1",
        "106319f74f2ebaf1897f011445373bf4666b2f3c06a6d3adbe1d3355a6cc715c",
    ],
    "episodes/episodes-s0-0088.parquet": [
        9112285,
        114847,
        "6026be420bc3dfe61699f3fe0af38e631150b51ae7393a18656ab9aee88ea262",
        "c6017ed6de1c660be550209b486863f6ef1a531d4ad317d4c8c6630d3c78192f",
    ],
    "episodes/episodes-s0-0089.parquet": [
        8360473,
        114575,
        "3972ed836f39095d19e83adcd6fdf7bb586159b83b8851a07e94f9d522778b47",
        "eabc71a9f48185bb41d50bbac3f698e8ffd13d119fdb43fb3f5d0dccd247d864",
    ],
    "episodes/episodes-s0-0090.parquet": [
        8422195,
        114564,
        "0a1933a00f8e4de1850c0acfaab3794d9f98d13285e0e4f8652a4c9b9090bd82",
        "b12eb5bd7dc79f00dee5ee4fb95ad02745d6b226874de4adf142a1680d014f22",
    ],
    "episodes/episodes-s0-0091.parquet": [
        9627210,
        114889,
        "61aba4710ad4afdd71569b4be95caaba9a9d601ab551250497ab7999dd22048b",
        "e2026fea6c5c3b9b5516919115a3a029d1ea5a44376dbf354e511072fc579e03",
    ],
    "episodes/episodes-s0-0092.parquet": [
        8502325,
        114553,
        "d9f96cba241391a1ff05d6c45204a33445274caa5f963919fbfecc711b0fb1ca",
        "430d81e942511413cd6cc60e5fe8eaabf8d6a54b63affe723e852f53051633e0",
    ],
    "episodes/episodes-s0-0093.parquet": [
        8602714,
        114734,
        "2a4946798ca774153e776ad2cf8c7a6326fa44ffbebc12bf960c9397d3476dc5",
        "90dbce37fdfffb6c8235857177432ed1b07065d6a1d59e80720f0a85f4d82df3",
    ],
    "episodes/episodes-s0-0094.parquet": [
        8996979,
        114835,
        "8030de77c3c888b852e51f815619b1f32a6652a00b1d9db4e400b95718786bc7",
        "d94cc104c488ee1dda968c55afa94360a764b568f6a3a1f26ea7c76b466fba99",
    ],
    "episodes/episodes-s0-0095.parquet": [
        8142919,
        114318,
        "8b395a752f46638d2d50b346d92b391b1246a995e16d12620169f682032e19f0",
        "c6b3631480a02b5fbb71a868b1a5fcd055ede39953d1caceb7b5498d2aa6e97a",
    ],
    "episodes/episodes-s0-0096.parquet": [
        8453684,
        114687,
        "152efb667bcddbd79e34b0c0a56119ecca7a6df72859e9eeacdd299fa07405d1",
        "23cd938c341d857c803866e79db93622cb22b4b70678275e0a708c5b06429660",
    ],
    "episodes/episodes-s0-0097.parquet": [
        8641638,
        114586,
        "4189b39961acdb70e04eb96b44c483ed41feb0e0c87aa526aa6107d2e3b1c298",
        "24f1bb69f8dc269793bba7827a11afe7fe09769bb7ce7cb5adea7c5a342907be",
    ],
    "episodes/episodes-s0-0098.parquet": [
        8250773,
        114395,
        "92faf639bc356bd8bd65c2b4b5867d8e2692e1493e199c3e5e695f2cb3a14f28",
        "f3906700ab7481850f3c8ce4ce68c58526ecdaae5283e6a8a413677d1bb246d6",
    ],
    "episodes/episodes-s0-0099.parquet": [
        8162587,
        114783,
        "4e3a52cd903414efc012f6f733af97d4c3e9e8c9a59b22690117e3bfc4060966",
        "ffc6d66501d854371f864e90ae7193cc2b9204d5a6272ee8560c8e8b9cfde94d",
    ],
    "episodes/episodes-s0-0100.parquet": [
        7437326,
        114458,
        "564a32c5a0f2ee913ce8d387598f6d71e44c48ca9b8d5a69875951b8230c0a41",
        "28f37f8c34e4cfb695184f64b5dfc98000b14ea9e4bba690f77f97e7622109e8",
    ],
    "episodes/episodes-s0-0101.parquet": [
        8376276,
        114397,
        "6fa4abd0da7d5d8ef0057c13a1e88c421d3a349ab31af9f27581a2a93f5e1778",
        "d8dfe41dbb71830f2b1344eda2a764e5c22b97b2a31f855a87f4e67c7f3c5734",
    ],
    "episodes/episodes-s0-0102.parquet": [
        9209772,
        114825,
        "56aa1f0a9cafce0b431202dcf2714dca41ffd0b524b74f8011c179913a47ee14",
        "898c1e3e889deb7cb0d43b5caafb3dc9d9947867bb40b16fc1be903896c1f3e4",
    ],
    "episodes/episodes-s0-0103.parquet": [
        8669768,
        114625,
        "dc80e7c1d6c2ee8d1fa873fa5812f73c0de47c8a693db52e024f2acb2987ffaa",
        "8618e111f212a6d640032bb78e85d5751d15ecac29c6a9173f201c1ee127eafc",
    ],
    "episodes/episodes-s0-0104.parquet": [
        10179870,
        114760,
        "54c39bf43fcb207e01cd20743cfb8c45dd9b67e28b5ebba60be6e5e07227a7a1",
        "048f3454306a6b1b7de7dfa132ade2f3827d9b768a04ace27eb0f6a708b36d81",
    ],
    "libero/data/collect-0000.parquet": [
        56691741,
        2467909,
        "813c4b9aca0b590cf5777724e67924065a0978510aac521e112a449a18fdb636",
        "40bc65fadd2d439414a69f175598812ac755a3170d5767e36a93fc392b6cd16f",
    ],
    "libero/data/collect-0001.parquet": [
        51719883,
        2187379,
        "490b833786ad5232acf20deee92e25546c83f5953dcdb88f531ba32d6596ce1b",
        "24f54afe1466b549feef2f1fac3ca8f8b91fa43edc5157b28286660d857f7021",
    ],
    "libero/data/collect-0002.parquet": [
        50874215,
        3087918,
        "9f059c85dddca4c55761f7bd80ab06252de3f8da2cfd8bd58a4f08cac5c564bf",
        "df79fd59e7e8b0e2cfea6ca29dbc29eb76f6bd90564a7171c3eab9393a3aef66",
    ],
    "libero/data/collect-0003.parquet": [
        55154407,
        2897929,
        "69bf9e7fedd79bf2699589966cf5d1994fe7df0174f90ab61d9ab6e0509fd931",
        "7330e2b8ac5e6b9162d3415a6b8cc25d2653c6aed244c89463c9a0d850e0909b",
    ],
    "libero/data/collect-0004.parquet": [
        56509619,
        2861561,
        "b225512c60200e4fcc2cf5c6b3aee76f2f86df9ec70354cce97e7f9676b2847a",
        "c20d5b89b0e8e10e82e2970997e4c20c3a774caa60e0b51201e13ef97e8bc17e",
    ],
    "libero/data/collect-0005.parquet": [
        54383902,
        2708679,
        "7bf90196dcd69d3c9d1444843cf6352970cf6e850756208ee0ba5768b17e6beb",
        "cd765bc49198cf1cb0c422e30dbc615b6a1a2334558b2eed13bed16ce09a0770",
    ],
    "libero/data/collect-0006.parquet": [
        50412411,
        1446037,
        "7b416fe6949555ad6e0ebd1713c56460aad46f2f631b3c64b07f2fa3ec74e301",
        "7c75ec3cec7ac608ff92af9822ea19d2d30fd0a029d07f3eba4aa4e15a2d332e",
    ],
    "libero/data/collect-0007.parquet": [
        49617395,
        2386052,
        "5c2ebf3a5e0156d49655af51114f604b36342dd8178c927fe1c54268978147b1",
        "419450542bb5cab6b937e1fe3bbf167b06e28714562bfc4c254dd707e4811c77",
    ],
    "libero/data/collect-0008.parquet": [
        52933142,
        2475749,
        "0a0a2a07ae3f84d23270b45fb21520a09430e017ee6b21a8923c17ec0e674657",
        "7ffc15fbc7ccb2471e26213e83f587e1918cf8882b4efb03c2fb26b8aeccacba",
    ],
    "libero/data/collect-0009.parquet": [
        53211464,
        2320812,
        "2d607b4358d750640009eebedbd18547475e13bbabc14a23a217e5c70f1b1cd7",
        "7b1ccf07d08b47e45d75ed0d5abf65266431e54d887218835bbb3866e738b505",
    ],
    "libero/data/collect-0010.parquet": [
        10137031,
        583394,
        "d69ded18c2ba6ec4558ddc6414f6485ccfdbd7c56a593b71ee6368845650bf59",
        "704055582832ad1a4539b7f66006ff07a258aa1a4c0f550a7bfeb8bba2807d7f",
    ],
    "robocasa/data/collect-0000.parquet": [
        37812156,
        501324,
        "420050235d890e4168f8e31751add183fdf69787c51521d5d05199f506a2e03d",
        "6e15b1492ab53994a92f3122f8eefb53dd9a7f1493e126fda637fbbc9897a410",
    ],
    "robocasa/data/collect-0001.parquet": [
        38437700,
        725548,
        "1a3cb2f787cfac570ba8695a744f4284625178702005395d30f868b22db16026",
        "21d102ce04eb63871e72df8206bfef384f0e17e0d8d0ff290810464b73035938",
    ],
    "robocasa/data/collect-0002.parquet": [
        35729273,
        916881,
        "6a83e14377da6c62cacc66c9e2819b6d8b52889ae5871f7465a7de9427de8578",
        "59ac12e316f267e46d31a5d31ac0a75b9dacd126ed3815261d3f0bd08713dbcb",
    ],
    "robocasa/data/collect-0003.parquet": [
        36457450,
        396367,
        "83147e195e44f29839288fc7953f846b4875f088476df208c105bc15741cb56a",
        "22499095142d9957cc1200925954934c0641215c885c5adb8a75a586e5a71ec0",
    ],
    "robocasa/data/collect-0004.parquet": [
        32279717,
        485812,
        "3a3a36e29d6ed51c840f42050b025e0b681e7da875666d40a2eac7ffd130257c",
        "e4d91c5530c5b3326830c45fe30e73bc5ef23ceff2dacdba19a9f3a70829de50",
    ],
    "robocasa/data/collect-0005.parquet": [
        32592607,
        546742,
        "00a880b60b48a1ef3154717eae8c4077b399575dabf87d405cf4558618fe54b0",
        "285a39685374cfdf8a06dc160bc868b968f90aafeccb69b07770066666f5e424",
    ],
    "robocasa/data/collect-0006.parquet": [
        39308709,
        526875,
        "8ee1d9caa0e8c18eefd1ece0002bd8d5bbfcd38f16bad787e6c15f087d57d39b",
        "976b3348ff829aa2a8e411e4ba13b07105ee9631d3e531ea57fd86b64703ecf5",
    ],
    "robocasa/data/collect-0007.parquet": [
        41050815,
        857750,
        "c27511fb2040f123bf0255d489eab2e62a9ed4130c87530a855aee489a859430",
        "43fd49afe8d45de3612d0b7a18c476ed093b4228c81399c6b535add64b2a71a2",
    ],
    "robocasa/data/collect-0008.parquet": [
        42323668,
        526885,
        "45209f386cccda4aaff18ed3c9d112c6a7f109613976f827e958d7f38870d420",
        "01404b3a9f63a89b95e958f88bbad0cdf60010116e39ecddde9599c8ae6d66b2",
    ],
    "robocasa/data/collect-0009.parquet": [
        39697273,
        965389,
        "915b61565af53487b9fdd4cacd75a3bb015d19d9595e8ab0167a14d5082931d4",
        "29eed77e89edab5c120dfa4aea2a86ca6ade083d16d016a64b61f737e5788c86",
    ],
    "robocasa/data/collect-0010.parquet": [
        42721109,
        756182,
        "a2bd7d76604b3c64cca80844d80eb1127340ac3a0351ae1f88da97f750220d8f",
        "41102b286df0b89f3bc868efb0eb42f3d77aac485ffe4f16f70b85ffcfa1d33b",
    ],
    "robocasa/data/collect-0011.parquet": [
        38430348,
        646518,
        "e4e9498f63777917295eedc807ba33c607b898ea92d1d87963c44cab64f47961",
        "6a44859ec48850f3ab9f1641e1c8577b4412392af8b7a3a71777b9f0b758a497",
    ],
    "robocasa/data/collect-0012.parquet": [
        36628006,
        450220,
        "66de4f02d2136bc3d635c7a66fe9177d08c8a238d2f2662b07000564d9e34fed",
        "d959a27971ba14ece76b25206f0e6040121650717cc7040cf139d978508710d4",
    ],
    "robocasa/data/collect-0013.parquet": [
        30865007,
        595016,
        "2031710ceb4794920a84535267e41f2c401f47668faa675e3732ed052750809e",
        "be51bef8f9c1db18e929adad0a538521807cbf6b7235a700187ae19ff5187519",
    ],
    "robocasa/data/collect-0014.parquet": [
        39045990,
        572367,
        "735bb844d3b4cf50a38e75d04ae0fc2740845bdfb40a7c839b447f2b69fbc591",
        "3793981ffcc34c287133970ba023519fc0a2096f879032dc6109f2475cbae97d",
    ],
    "robocasa/data/collect-0015.parquet": [
        40034210,
        693957,
        "01c8187626bdb4468169be591d66bcae6e82caf960a5876bba20237c3a80bb7e",
        "c1455e8c5d3f9eb8d5326cee883379d38866fa0534a07a438e6ece0351f67a19",
    ],
    "robocasa/data/collect-0016.parquet": [
        16654881,
        367972,
        "1a216cc7b1b8f95c46ba015b6d2b86a32c097388f592c5b60a3e8ef9aef4cb06",
        "0bdc1e58bcc398753536440b20e35b2883ce2c77cb7347531f8c57ec9608968d",
    ],
    "robotwin/data/collect-0000.parquet": [
        24538330,
        1201391,
        "a7de15da61bc14745d7005e70080cffd1176bfad7f14ede8b6b6d598f994d59d",
        "24a3b4fa3cd1844c2e2fe7971058d15bb48301f686dc6ba7cd9ec73adfb94032",
    ],
    "robotwin/data/collect-0001.parquet": [
        23739837,
        1166032,
        "d48e9ce0dfeb48c41559035fd60c7af9e5c1c5c36024ced8294d588ae6d81b5d",
        "79383ce3cc5bb40bf60c2f45c8c9b362db5c0bc220f9d57a7617c9ea68479a2e",
    ],
    "robotwin/data/collect-0002.parquet": [
        21798224,
        981943,
        "e7f8b0681556d7c5d9ddd971f06f1d64bbe480127d30d95022f5a21c16ae475e",
        "ecf10a0a48f379afa0455fcb4de82a7e98b360518afaf7a55c9197e80586d4c8",
    ],
    "robotwin/data/collect-0003.parquet": [
        26045949,
        1203223,
        "d20e19f777ab7f9da9c27fbe14caf277e0589a5953f5bfe62c36df2f4db850e6",
        "d1fcbee9f5c6c8d4942fa23db6466472dd7f8d35cbec770f49054a03f8694596",
    ],
    "robotwin/data/collect-0004.parquet": [
        22621771,
        1138777,
        "83a221f48b1e2590faad3d0ab31036e1b6f0663b8c5bdc16733059022e2c1c1b",
        "9e9a4807ce9906ceab7984e72eaf958153a2a4420158cb6a665a1f29bc69d80a",
    ],
    "robotwin/data/collect-0005.parquet": [
        21614338,
        957776,
        "199a3a079ceb07a51ea053d4cfbe0a44e8efae63a3a3079494c24187d4e283f3",
        "de1870c36b99cd05919494859d924bb58af18aa6ea575cf8f7701dc9a9bfcc9e",
    ],
    "robotwin/data/collect-0006.parquet": [
        13613703,
        674819,
        "30f283af71f7a086380ac78ce2930567783211421d29f197b260b867f57db422",
        "fe86866690c0c427580b256a5444ad0062d93c27fcfacd5d887f1f414603b558",
    ],
    "robotwin/data/collect-0007.parquet": [
        25018749,
        1252849,
        "c2b3033d3614e5a1731b6e882964a86c885fb05da7db751b93c01082c3df0ac7",
        "32ad4285b59d98e23ced1e794769ec2014b57e333f112395af47b6fdf5d5f511",
    ],
    "robotwin/data/collect-0008.parquet": [
        25306356,
        1369124,
        "e79a676691e0c3342a8786232b690cef096f6ca13f55468fc918c9efcbee1f56",
        "a48b2764e7dc6b03200693ea382e79d8a9eb35ec715f1ad7ff10e0abf1208b76",
    ],
    "robotwin/data/collect-0009.parquet": [
        19328197,
        737548,
        "6fe9f9b848d58aa9367018db6c9b0b26f7ff1824b6c76702be7c865d09d02242",
        "adf67c661fdd5617758b79f188d7dac7f33743c466a5aec18662d77225cd88c0",
    ],
    "robotwin/data/collect-0010.parquet": [
        22263730,
        1011382,
        "76461d77be0a2fb898e95cfea4e333c36d001f866d1f5ba1250d11c8e8cbe444",
        "58641075f25a08f0da4a4b8e9fe676e5d9325ccb502c67de4110793d9c930059",
    ],
    "robotwin/data/collect-0011.parquet": [
        27112101,
        1330250,
        "284caeee662372b5b4bbda86c589bcbb001b0b02a7d211c599e03801044d8d7f",
        "58e55151650b19bdbbd18b6ab80c24d0fd24aee58088e7f913a3ca50ea956fdb",
    ],
    "robotwin/data/collect-0012.parquet": [
        20757675,
        979090,
        "88cf60c1196bb68fd8378f7fcb35ecebd0fa84eb698785334efece6a27179d22",
        "eb74f661bbce27550fd6e9fa5f3e8fd12ab694bde86f6b81a20f6939a388c748",
    ],
    "robotwin/data/collect-0013.parquet": [
        25448106,
        1186676,
        "02ac15cd12225b29c19d57d919dfae52f805a9ebce9d15a4b55c6496a18ac351",
        "03231a66a82af6c2c10c53efc82b399e8fa619180ae49cf50be0d71d2f5e1103",
    ],
    "robotwin/data/collect-0014.parquet": [
        21030687,
        896935,
        "0dea8dbf22ed36ae0837673e88ac481dad387250a891061a22bd9dae5b546170",
        "3e67b7e8c2cedadc9f51fad6d75a4ebdbc10c2758652e7434e1ebabf708eafc0",
    ],
    "robotwin/data/collect-0015.parquet": [
        16026362,
        796451,
        "10aa9085785504457865d36c2df14086f6b1af2292756b5e0e19ed97dbbd2da8",
        "78b1b134ec06228404dd8e3f6cce86d6d2dddb5aa501d4ee769a9e824393886d",
    ],
    "robotwin/data/collect-0016.parquet": [
        164129,
        28002,
        "dfaac09e323a4847154a44b6aca81c260f2b3db900224de67bd53c2c4ff70604",
        "a3032a4cb9c061653c9fc2f4da8d247a409816dca2596d7dd83d62b6db29bbbf",
    ],
    "robotwin/data/eval-0000.parquet": [
        11180729,
        297689,
        "0a4152d44552be5e8055075538a01496ff860f34556b2ec8e65a86e352b21097",
        "a42425c20696b4c67e232dbbdc8d3702244cbeb62bd6128d1c565f1334e5de2d",
    ],
    "robotwin/data/eval-0001.parquet": [
        14712317,
        358563,
        "8b650d821cc7572550fe62f3d52141e42d7ab2c268d4f894d05b18bcd493ec74",
        "6ce317a134660698256ca413d31b1aee4d9305332cf5430367b5cebb3a8d4c40",
    ],
    "robotwin/data/eval-0002.parquet": [
        11263878,
        221026,
        "42158074735c1ed662f8dad8ff2987d6a5669bf886a14d803381e219fd9381ab",
        "a0b9d92019794b9c6ecb2a6f772d55541b8a42eefc80f8a9ca8599f8bd794349",
    ],
    "robotwin/data/eval-0003.parquet": [
        8774521,
        281742,
        "e48439181fff2cc0d44bd84930feff146a41de95396d1ac9e4147f732acd8fed",
        "acc7ea2f9b0c8081d003a1c07e5fcb6af739222a0e2a78931bcf5e520160800f",
    ],
    "robotwin/data/eval-0004.parquet": [
        18715014,
        781695,
        "2149aa4734dc348c526e32349f8e8419b9bb13d3927547990b3f559e7325cb9f",
        "16aebb9c5ca0fa8c8d21139687699ab12d4df01d750c2dd0bf1930e9a9a96c56",
    ],
    "robotwin/data/eval-0005.parquet": [
        12487454,
        404314,
        "065021d1a4a6f6e3ba84a9c94d1783b763830f197a22b6cb6aee7b31d341ef14",
        "ab8c88de7cae93bea387807baf5db31671d4ba2bf7588ec10a1d0dac8a94ec94",
    ],
    "robotwin/data/eval-0006.parquet": [
        12358336,
        282540,
        "70b50b5dedaa59fd8c3a5817d6edb2cbb614dd6a2db4f4ea7a7fb73da88ebd0b",
        "eed4eaf548a184cdb130553deb90ea2cfff1373283b81f6cf50bdd17d0faec4f",
    ],
    "robotwin/data/eval-0007.parquet": [
        9934165,
        275056,
        "83073540c827d02e09b60a7cd115e139b1ff2fe49a2a36d22f44e1f3841370d1",
        "89d27f067e215364c0b744f545bc17c584dc0270de6e8820c6cfe15ef4cba46c",
    ],
    "robotwin/data/eval-0008.parquet": [
        8169998,
        228420,
        "f310e2765833c47c48784aadd531f3f460eca2e02a7af7e477661881ab104f9d",
        "8086878d88fadacddef9f4dd13e24b2aa95bee7c734567c92c7ad789c821919e",
    ],
    "robotwin/data/eval-0009.parquet": [
        15448972,
        467014,
        "a2e8a9b5dfc82d95de9928acdc876fe58f225db5be000d3acbfc8c3b5addcbb4",
        "e05fa4b755bb055f1af9e8ccaaaa40bbef65d7b68d365b64972ce24f0f373435",
    ],
    "robotwin/data/eval-0010.parquet": [
        20524879,
        568821,
        "fff88e153b93f4c382369497b43e15b40752b8d44b692585c4b787d30625c8b1",
        "cd07d77eda40525be71e6b2518149ac13a2539e7cb378121e25522d045f52f5c",
    ],
    "robotwin/data/eval-0011.parquet": [
        20016992,
        660682,
        "2bf14f966c9d1ae61f2025608fd0a863769e39754446d256c64de8a29d7ce315",
        "8ad460876f793f008d164d840d5f272d491c98afff50e6d1a7ae315b8256cc71",
    ],
    "robotwin/data/eval-0012.parquet": [
        19540689,
        660893,
        "c9cde4db2465f38c8de82dd9f0fac541d816c7f39e7b6f565f1f4bd98bfb5170",
        "a651622cf77739225eb41f5435a1535ee1ce1c7eb4c926fa6f7db4333f84fddc",
    ],
    "robotwin/data/eval-0013.parquet": [
        4485636,
        181962,
        "353e875232e60bdc867ee0fa05517625c8e602f161a560310a7693a38e5178da",
        "b34476cf142115c01566cc775e2a516858cca85d170e80635e4c53f797e583a9",
    ],
    "vla_arena/data/collect-0000.parquet": [
        52895874,
        2860845,
        "3df4f5ba9193c80784c574a0b8822134f06624c7c986d0c66296f618cae35d5c",
        "833b611eab38c849014ff8f343e2e5d609d5f8bf8f089f9d6571c9aa36317128",
    ],
    "vla_arena/data/collect-0001.parquet": [
        39262090,
        1785080,
        "b3a29713c30f2dd7d3d242751ca8f0c9826141191ae6d4f970b2bccf098b10ef",
        "ba10ca4e398b6dca3a8a48779e8050875e22c619d1767a923e3b1cbe8855d554",
    ],
    "vla_arena/data/collect-0002.parquet": [
        49270969,
        2477181,
        "544ecf224230067875403fe781c3383171fd0b54029874689926f57966d90c3b",
        "d0585fa508e7a7b504d3bafb768337bf9326dcee6e8f16de57ddb555da0390a5",
    ],
    "vla_arena/data/collect-0003.parquet": [
        45541978,
        1783881,
        "ded70dd64cdb57cd6bf218051c4c85df2e5e3b08b8b7202a61a4a1a409ba38e7",
        "6b2862dc60773005b23cf65482abc3af29091248115f2440ea35d6375fc8ef50",
    ],
    "vla_arena/data/collect-0004.parquet": [
        51728420,
        2613297,
        "2093da8783ee59d4673bd267d496a0cdeff73ec5462d6a87e2684f0172e2fdbb",
        "8128c36cc91d37f0bcc995af516cea7de236cb1b539eed7e4458c2db740bdb4a",
    ],
    "vla_arena/data/collect-0005.parquet": [
        44780570,
        2335042,
        "b487bb630045724ba08d423f29ce862946989e2e0cdffd9dbc56b218702a5d98",
        "883f35893657f4a31350cc99e8b0d332fc6c06cf3a1770d27b13c3a9aa64db0a",
    ],
    "vla_arena/data/collect-0006.parquet": [
        123511,
        28103,
        "ad73d3c5379bff104113d7c3bfeee28cd77dcea242a8c5e8b769a10af2fa3f01",
        "591f81c8abb33ff61319d3176f1dd9fc6bd89c779f8e173ef9ed595914ce77c7",
    ],
    "vla_arena/data/eval-0000.parquet": [
        53289511,
        3154677,
        "7f66e06db03c64332b59fc47cb5b9d487a30c35fdbaa622d1ad9e222017e06a2",
        "1bb6bccf5fb046d0510b686865813b7b83af88c1d0cddeeb587cea4647201f33",
    ],
    "vla_arena/data/eval-0001.parquet": [
        55757888,
        3038619,
        "cec3321acc41558eb6430381981f25df3d5756aa85095da425ff7d8412e69a0c",
        "44aaef0c0bfb3da26088af7388e6833891ae6d0c9db8e2617b94c510fd4af11f",
    ],
    "vla_arena/data/eval-0002.parquet": [
        49553959,
        3129633,
        "f1659150bd51f1e18dd2ca2e2f4598704f51e596b10431dd0fc0137ffc9a931e",
        "c4474e5501ff6bbb15fa025d346e625aa887c239da824120b7ebae105928451f",
    ],
    "vla_arena/data/eval-0003.parquet": [
        52797355,
        3132793,
        "9f97b057c34852f7e82007d5e01573af71c63db36872a01cac922502c3b9fcc0",
        "cd2ac34a1def7f707e771d48f82349ea227e36a880177472423725b07d7066f6",
    ],
    "vla_arena/data/eval-0004.parquet": [
        53266969,
        3065685,
        "d42bbee23a37b8ed6ac500cad2a308c44ae5920627fbea9c567bea70b93bd823",
        "276fb98add4a2b602f31e3686b388f9e88bf82d9d98474ecda79d1a7cb29ed85",
    ],
    "vla_arena/data/eval-0005.parquet": [
        46833794,
        2556308,
        "74ed42ced7db6cdf12f33679b215a42d06df64b04672ee91de3fcde742f0966a",
        "dbf46cbe7b64eb99003edba6d558c310c4018c654d7baebcee103d782212a954",
    ],
    "vla_arena/data/eval-0006.parquet": [
        50029640,
        2892845,
        "137433adafe60351c60e597372a2a9dde0476d7bb08dce9dc84b91cf8377c654",
        "917b50ade0213ffb19cd0a451657ffc6c1dc6f791b5bc9d1e4d5fd546a5ab43b",
    ],
    "vla_arena/data/eval-0007.parquet": [
        52880834,
        3075665,
        "cd346f02a5e6d4e11b2c7cbd0fd5026ecce4d29d3dfdf6f8c11a0af0b147ed6c",
        "9ed6ead1c9dc963b3d00706f98f03dbad28deb7a6003353fd57fd05360eb2b6a",
    ],
    "vla_arena/data/eval-0008.parquet": [
        51255946,
        2882295,
        "483d2a407e875946878a09f626fe530be8046255e564a3a2c9c50c8a982bb9b6",
        "f44a4986eb09eabf5a5ea5ba34174c490e10867ebc116f11e7f950c9794a34bf",
    ],
    "vla_arena/data/eval-0009.parquet": [
        39464336,
        2066432,
        "efca2e458476a9bc52ee0fc4b367dadd3c9991a23bdba104951391370060bad6",
        "cb1cbe7cd2655a829c003f79462feb041a5c286043d494568a8d3f58593617f6",
    ],
    "vla_arena/data/eval-0010.parquet": [
        32531127,
        1561163,
        "1e1e85ac78e752cc110b2c565f6d6e925d04142296fe5f1b95b0c69043a4a5d3",
        "9144b2ed5e5319691facc8fb40703981aa7627e083615f4acc49d187964cafeb",
    ],
    "vla_arena/data/eval-0011.parquet": [
        46196842,
        2348532,
        "9cbd3eed6054fefffd843eb2103f09de9cac0cf586ef6ca55b5a29b9f598b38b",
        "751a6723f54daee7eec15c19e5b64133503b2a2abf136ed708534f91bb0a21d5",
    ],
    "vla_arena/data/eval-0012.parquet": [
        44566600,
        2461195,
        "d4667a95973a56c8270229186fb27b91edc85704f4767cf887d4a849605053a0",
        "8097eac5030965f45d8219b2516ac76c2262b1fb08327acbc3e9c8bea8e0f589",
    ],
    "vla_arena/data/eval-0013.parquet": [
        53270740,
        3032499,
        "cfd8d065e9f36c779ce3a9e5858fc313b143c47ca2ec84cfd51d7992d0697af6",
        "b9cbe609c5cdfd09309e64bf62230d643681378ee2a7e90245b35f1b59d1e9fa",
    ],
    "vla_arena/data/eval-0014.parquet": [
        49000363,
        2780730,
        "32a73876952a95c948c2ae65c8f5ea0828040e466ab1037f262961214f35071b",
        "f8f188a66973d9aef2186a574705c7cde0faa846f8287052ea4c6d5e13df869a",
    ],
    "vla_arena/data/eval-0015.parquet": [
        47013492,
        2666333,
        "b8ff9adf35e7519f53ab284a5f1c6a66968d2ff46283e5d62aa77c0917043275",
        "ebfc05b07232950b32c083fa61a6220757ceb5f63d76393fc24ecd793815a5e5",
    ],
    "vla_arena/data/eval-0016.parquet": [
        52191641,
        3025423,
        "348b1884eeb0005fcac14201cae65577fc6afca1d996bd120ba7effe7279b166",
        "3942f92f34dbd73ac4e014f787299c2691f81ebb8ca38482139e616d0ca89edc",
    ],
    "vla_arena/data/eval-0017.parquet": [
        4975135,
        308666,
        "87bd8c7e9720d8eeb9098af593b89e39c6df332a6c4f340a006f07eee23b824a",
        "321cc1db3e3de37c68566d00148063116724a62ceede72ceb178a361b6cb98ed",
    ],
}
import pyarrow.parquet as pq


def footer(name):
    size, n, expected, _ = TABLES[name]
    path = CACHE / name
    cp = CACHE / ".metadata" / name
    if path.exists():
        with path.open("rb") as f:
            f.seek(-n, 2)
            data = f.read()
    elif cp.exists():
        data = cp.read_bytes()[4:]
    else:
        if OFFLINE:
            raise FileNotFoundError(path)
        with session.get(
            ROOT + name, headers={"Range": f"bytes={size - n}-{size - 1}"}, timeout=180
        ) as r:
            r.raise_for_status()
            data = r.content[-n:]
    if digest(data) != expected:
        raise ValueError(name)
    if not path.exists() and not cp.exists():
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_bytes(b"PAR1" + data)
    return pq.ParquetFile(io.BytesIO(b"PAR1" + data))


def benchmark(name):
    return "robodojo" if name.startswith("episodes/") else name.split("/")[0]


def index(name):
    t = footer(name)
    cols = {
        t.schema.column(i).path: i
        for i in range(len(t.schema))
        if t.schema.column(i).path
        in ("episode_id", "task", "init_index", "seed", "outcome", "layout_id")
    }
    rows = []
    for j in range(t.num_row_groups):
        g = t.metadata.row_group(j)
        if g.num_rows != 1:
            raise ValueError("Expected one episode per row group")
        a = {k: g.column(i).statistics.min for k, i in cols.items()}
        if a["outcome"] == "success":
            layout = a.get("layout_id", a.get("init_index", a.get("seed")))
            rows.append(
                (a["episode_id"], f"{benchmark(name)}/{a['task']}/{layout}", (name, j))
            )
    return rows


def catalog(annotations):
    with ThreadPoolExecutor(5) as pool:
        for group in pool.map(index, sorted(TABLES)):
            yield from group


def read_views(name, keys):
    path = CACHE / name
    if ".." in Path(name).parts or not re.fullmatch(
        r"(?:[a-z_]+/)?views/[a-z0-9_-]+\.tar", name
    ):
        raise ValueError(name)
    with (
        checked(CACHE, name).open("rb") as f,
        tarfile.open(fileobj=f, mode="r|") as archive,
    ):
        for member in archive:
            stem = Path(member.name).stem
            if (
                member.isfile()
                and member.name.endswith((".png", ".jpg", ".jpeg"))
                and stem in keys
            ):
                yield stem, frame(archive.extractfile(member).read())
                keys.remove(stem)
                if not keys:
                    return
    if keys:
        raise ValueError(f"Missing observations in {name}")


def convert_selected(selected, annotations):
    groups = defaultdict(list)
    lookup = {}
    if any(benchmark(item[0]) == "robodojo" for _, item in selected.values()):
        with checked(CACHE, "views/metadata.csv").open() as f:
            for r in csv.DictReader(f):
                if r["episode_id"] in selected:
                    lookup[r["key"]] = "views/" + r["shard"]
    for key, (_, (name, j)) in selected.items():
        groups[name].append((key, j))
    for name, pairs in groups.items():
        t = pq.ParquetFile(checked(CACHE, name, TABLES[name][-1]))
        cols = [
            k
            for k in (
                "episode_id",
                "traces",
                "prompt_text",
                "instruction",
                "outcome",
                "task",
                "views_shard",
                "model",
                "seed",
                "suite",
                "protocol",
            )
            if k in t.schema_arrow.names
        ]
        episodes = {}
        shards = defaultdict(set)
        for key, j in pairs:
            a = t.read_row_group(j, columns=cols).to_pylist()[0]
            if a["episode_id"] != key or a["outcome"] != "success":
                raise ValueError(key)
            episodes[key] = a
            for step in a["traces"]:
                for image in step["image_keys"]:
                    shards[a.get("views_shard") or lookup[image]].add(image)
        paths = {}
        for shard, keys in shards.items():
            paths.update(read_views(shard, keys))
        for key, a in episodes.items():
            msgs = []
            targets = []
            if a.get("prompt_text"):
                msgs.append(dict(role="system", content=a["prompt_text"]))
            for step in a["traces"]:
                images = [
                    dict(type="image", image=paths[k]) for k in step["image_keys"]
                ]
                kind = step["kind"]
                if kind == "tool_call":
                    name0 = step["tool"]
                    tid = step["item_id"] or "call_" + str(step["step"])
                    fn = dict(name=name0, arguments=step["arguments_json"] or "{}")
                    if step["ok"] is not False:
                        targets.append(len(msgs))
                    msgs.append(
                        dict(
                            role="assistant",
                            content=step["text"] or "",
                            tool_calls=[dict(id=tid, type="function", function=fn)],
                        )
                    )
                    msgs.append(
                        dict(
                            role="tool",
                            name=name0,
                            tool_call_id=tid,
                            content=[dict(type="text", text=step["output"] or "")]
                            + images,
                        )
                    )
                elif kind == "message":
                    if step["text"]:
                        msgs.append(dict(role="assistant", content=step["text"]))
                elif kind == "launch" or images or step["text"]:
                    msgs.append(
                        dict(
                            role="user",
                            content=[dict(type="text", text=step["text"] or "")]
                            + images,
                        )
                    )
            meta = dict(
                episode_id=key,
                source_episode_ref=key,
                split="eval",
                suite_or_task=a.get("instruction") or a["task"],
                layout_id=selected[key][0],
                success=True,
                success_evidence="Native episode outcome",
                model=a["model"],
                benchmark=benchmark(name),
                seed=a["seed"],
                suite=a.get("suite"),
                protocol=a.get("protocol"),
            )
            yield key, [dict(uid=key, messages=msgs, supervise=targets, meta=meta)]


if __name__ == "__main__":
    main()
