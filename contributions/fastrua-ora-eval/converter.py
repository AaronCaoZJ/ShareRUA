"""ORA simulation evaluations | Local ShareRUA conversion | Apache-2.0
FastRUA (Hao AI Lab, UC San Diego) published the original data. ShareRUA Maintainers (StarVLA Community) curated the subset, implemented the adapter and validated the sample.

Python 3.10+. Install with pip install requests Pillow.
Run converter.py --out review for three samples, --all --out data for the capped set.
Use --source-dir PATH to reuse a local author snapshot. --offline prohibits network access.
Keep original terms and attribution. Never execute recorded commands or actions."""

import argparse, gzip, hashlib, io, json, os, re, shutil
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


SOURCE = "ora"
REV = "0d12b1adc2db66960bc1971df62ff66283163b4f"
ROOT = "https://huggingface.co/datasets/FastRUA/ora-traces/resolve/0d12b1adc2db66960bc1971df62ff66283163b4f/"
SAMPLE = ["ep-6e0973fe789f", "ep-c03a8c37d8e9", "ep-64460e9dc1d3"]
CAP = 10
EXPECTED_COUNT = 2687
ANNOTATED = False
SUBMISSION = {
    "schema_version": "sharerua.submission.v1",
    "slug": "fastrua-ora-eval",
    "title": "ORA simulation evaluations",
    "summary": "Open models operate simulated robots through tools and Python across five environments. The pinned ORA index yields 2,687 in-limit successes after layout caps for evaluation. ShareRUA Maintainers curated this evaluation-only adapter.",
    "benchmark_id": "custom_ora",
    "contribution_type": "public_dataset_conversion",
    "source_track": "native_agentic",
    "cot_source": "native",
    "dataset_split": "eval",
    "training_eligible": False,
    "contributors": [
        {
            "name": "FastRUA",
            "affiliation": "Hao AI Lab, UC San Diego",
            "role": "Original data",
        },
        {
            "name": "ShareRUA Maintainers",
            "github": "rua-index",
            "affiliation": "StarVLA Community",
            "role": "Curation, conversion and validation",
        },
    ],
    "hf_dataset_id": "shareRUA/fastrua-ora-eval",
    "source_dataset_url": "https://huggingface.co/datasets/FastRUA/ora-traces/tree/0d12b1adc2db66960bc1971df62ff66283163b4f",
    "license": "Apache-2.0",
    "holdout_verified": True,
    "holdout_statement": "All selected trials and their context windows remain in eval. No training rows are exported. Success filtering precludes estimating benchmark success rates.",
    "dataset_meta": {
        "data_origin": "public_dataset_conversion",
        "rollout_method": "fastrua-ora-eval",
        "cot_pattern": "tool_use_trace",
        "execution_paradigm": "hybrid",
        "trace_fidelity": "offline_converted",
        "success_filter": "success_only",
        "declared_total_episodes": 2687,
        "environment": "simulation",
        "source_attribution": "FastRUA (Hao AI Lab, UC San Diego) published the original data. ShareRUA Maintainers (StarVLA Community) curated the subset, implemented the adapter and validated the sample.",
        "source_dataset_name": "FastRUA/ora-traces",
        "source_revision": "0d12b1adc2db66960bc1971df62ff66283163b4f",
        "source_project": "https://github.com/fast-rua",
        "notes": "The official step limit excludes 371 late completions and 429 unsolved trials. Of 2,757 in-limit successes, the pinned index places 70 above the 10-trial limit across six RoboDojo groups. The remaining 2,687 are the index-based selection across 1,411 groups. The layout key uses simulator, native task and seed. Repeated context windows count once per source trial. Review uses three single-segment LIBERO-Pro code episodes. The adapter handles repeated context and rolling observations by supervising new calls only. The contract describes the review sample. The Hub hosts only the adapter, documentation and metadata.",
        "policy_or_agent": "FastRUA ORA with seven open models",
        "task_families": [
            "LIBERO-Pro",
            "RoboTwin",
            "RoboDojo",
            "RoboCasa365",
            "RoboLab",
        ],
        "upstream_hf_dataset_id": "FastRUA/ora-traces",
        "upstream_hf_revision": "0d12b1adc2db66960bc1971df62ff66283163b4f",
        "upstream_source_url": "https://huggingface.co/datasets/FastRUA/ora-traces/tree/0d12b1adc2db66960bc1971df62ff66283163b4f",
    },
}
CONTRACT = {
    "schema_version": "sharerua.contract.v1",
    "embodiment": "Franka Panda in LIBERO-Pro",
    "execution_paradigm": "hybrid",
    "scope": "Review uses three single-segment LIBERO-Pro code episodes. The adapter handles repeated context and rolling observations by supervising new calls only. Excludes 371 late completions and 429 unsolved trials.",
    "cameras": [
        {"id": "agentview", "role": "observation"},
        {"id": "wrist", "role": "eye_in_hand"},
    ],
    "state_spec": {
        "coordinate_frame": "world or named camera",
        "notes": "Metres and radians for world poses, pixels for image queries. Camera calibration and measured state appear in the original messages. Read the frame tags in each request.",
        "fields": [
            {
                "name": "observation",
                "unit": "source-defined",
                "description": "Metres and radians for world poses, pixels for image queries. Camera calibration and measured state appear in the original messages. Read the frame tags in each request.",
            }
        ],
    },
    "action_spec": {
        "coordinate_frame": "world or named camera",
        "control_mode": "agent_tool_calls",
        "fields": [],
        "notes": "Python and tool calls use the episode-specific schemas. Query outputs may include crops and overlays in a variable number of views.",
        "interface": "Variable-size assistant.tool_calls governed by the supplied function schemas. There is no fixed action vector.",
    },
    "runtime_spec": {
        "action_granularity": "mixed",
        "active_vision_tools": True,
        "helper_api_doc": "Each dialogue carries the tools available to the model. Preserve the original tool definitions and read the system prompt before interpreting commands.",
    },
}
INDEX_SHA = "88d843ebcc1b91370fe1e855d8a8520a4071eff3b2a82e21748f31cf70aee6f9"
IMAGES_SHA = "43981cfc1cffe9d5760f6a73de3d4ddcf473627efd7b9ffe929c58925df68947"
SHARDS = {
    "episodes/episodes-00000.jsonl.gz": "4f522962f9b31add7cdd6d5c0fa29dbc126d36776b3efcc27895890a247ae97b",
    "episodes/episodes-00001.jsonl.gz": "0734f904a5949ab48bd267f491e6418e40a860a096eccf204ca4e2332f8edc96",
    "episodes/episodes-00002.jsonl.gz": "eee7e2bf331035d1ef324f1837407ad879e9c4de332244dfdff91b0c72120cf1",
    "episodes/episodes-00003.jsonl.gz": "26dfa3bf1067dc8edc383e789ee17750a56dda4fe41e678459a995706456befc",
    "episodes/episodes-00004.jsonl.gz": "928ec4f2fd50530ca80c237eb1f32a1d14a2b383364ea7fda1857737ff34a6c3",
    "episodes/episodes-00005.jsonl.gz": "537aa94429f4d8b75c416ae1e36c644bd2c670208c6811b87959088c2f28d44d",
    "episodes/episodes-00006.jsonl.gz": "60c39198894549d936f7ca328030ecdbbe27e91145e7de9e65108f41e1e2206d",
    "episodes/episodes-00007.jsonl.gz": "97f4e6d62a556d4fa7659ce8eedfce6def9aed1580b551fc9dee7f5d27dbeb46",
    "episodes/episodes-00008.jsonl.gz": "71b785dd013a7cfb0ebcec0fdbc64b32ef60ad5c337d52ffa4b9e8becaa478b4",
    "episodes/episodes-00009.jsonl.gz": "4584705699ff4d4ba34c0e618b6e14edb6644a18231cdd373cd90c2c1c1e94e2",
    "episodes/episodes-00010.jsonl.gz": "9d3f631df349e047c958ceaa75fc5a2d4206f7c1c8232084185a99d519d09e2a",
    "episodes/episodes-00011.jsonl.gz": "065f018ed9fafd6814878c23c0cd34119c7c3718094a4098ac10ed6ad6defd1b",
    "episodes/episodes-00012.jsonl.gz": "51a6e1393749047f93a103cacac1a215f0ffd1df39976db6bf61b4debd82d7db",
    "episodes/episodes-00013.jsonl.gz": "4bf1c223ba59b809d56002346c72fdb0a3662fe44d31bcd1bd16cae8ca208d43",
    "episodes/episodes-00014.jsonl.gz": "c50aab7a97eb571a106acd69f0ea6dbd7af1c59a65e82724c39748c44a8f7c93",
    "episodes/episodes-00015.jsonl.gz": "a1e69d04d33a4b8e22ddf879af40459a38669357603462445ee6380ab0325181",
    "episodes/episodes-00016.jsonl.gz": "34a016ceb47ae51aa57d7e45f93575a0f9273a04b3328f26a3580476cdf325ad",
    "episodes/episodes-00017.jsonl.gz": "6994ef3293a05b85377a6032dcba54f965a113e5cd89ad449558a02e2172ba85",
    "episodes/episodes-00018.jsonl.gz": "e52879c21498847a0136e9df16d9a3ef7020253b54c59fbe01f2ce3cb1d3528b",
    "episodes/episodes-00019.jsonl.gz": "e245cce97b7b897f7c6e30f19bdd9a4db517c52d7687ecb5d2b064c260486b66",
}


def catalog(annotations):
    with checked(CACHE, "index.jsonl", INDEX_SHA).open() as f:
        for r in map(json.loads, f):
            if r["labels"].get("success_within_limit"):
                yield r["episode_id"], f"{r['benchmark']}/{r['task']}/{r['seed']}", r


def get_image(info):
    sha = info["sha256"]
    if not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError(sha)
    temp = CACHE / "blobs" / sha
    shard = info["shard"]
    if not re.fullmatch(r"images/images-\d+\.tar", shard):
        raise ValueError(shard)
    start = info["offset"]
    end = start + info["bytes"] - 1
    if temp.exists():
        raw = temp.read_bytes()
    elif (CACHE / shard).exists():
        with (CACHE / shard).open("rb") as f:
            f.seek(start)
            raw = f.read(info["bytes"])
    else:
        if OFFLINE:
            raise FileNotFoundError(shard)
        with session.get(
            ROOT + shard,
            headers={"Range": f"bytes={start}-{end}"},
            timeout=150,
            stream=True,
        ) as r:
            if r.status_code != 206 or not r.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {start}-{end}/"):
                raise ValueError("Invalid image range")
            raw = r.content
    path = frame(raw, sha)
    if not temp.exists():
        temp.write_bytes(raw)
    return sha, path


def windows(a):
    for seg in a["segments"]:
        messages = seg["messages"]
        schemas = seg.get("tools", a.get("tools"))
        targets = []
        for c in seg["calls"]:
            p = c["prefix"]
            if messages[p]["role"] != "assistant":
                raise ValueError("Invalid assistant prefix")
            if c.get("tail") is None:
                targets.append(p)
            else:
                tail = seg["tails"][c["tail"]]
                context = messages[:p] + (tail if isinstance(tail, list) else [tail])
                yield context + [messages[p]], [len(context)], schemas
        if targets:
            yield messages, targets, schemas


def convert_selected(selected, annotations):
    groups = defaultdict(set)
    for key, (_, r) in selected.items():
        groups[r["shard"]].add(key)
    (CACHE / "blobs").mkdir(exist_ok=True)
    with checked(CACHE, "images.jsonl", IMAGES_SHA).open() as f:
        index = {x["sha256"]: x for x in map(json.loads, f)}
    with ThreadPoolExecutor(10) as pool:
        for shard, wanted in groups.items():
            with gzip.open(checked(CACHE, shard, SHARDS[shard])) as f:
                for line in f:
                    a = json.loads(line)
                    key = a["episode_id"]
                    if key not in wanted:
                        continue
                    if (
                        not a["labels"]["success_within_limit"]
                        or not a["result"]["success"]
                    ):
                        raise ValueError(key)
                    rows = []
                    seen = set()
                    for i, (messages, targets, schemas) in enumerate(windows(a)):
                        msgs = json.loads(json.dumps(messages))
                        refs = []
                        names = {}
                        for m in msgs:
                            for c in m.get("tool_calls") or []:
                                names[c["id"]] = c["function"]["name"]
                            if m["role"] == "tool" and m.get("tool_call_id") in names:
                                m["name"] = names[m["tool_call_id"]]
                            if isinstance(m["content"], list):
                                for b in m["content"]:
                                    if b["type"] == "image_url":
                                        refs.append(b)
                        if not refs:
                            continue

                        def sha(b):
                            return Path(b["image_url"]["url"]).stem

                        paths = dict(
                            pool.map(get_image, [index[h] for h in set(map(sha, refs))])
                        )
                        for b in refs:
                            path = paths[sha(b)]
                            b.clear()
                            b.update(type="image", image=path)
                        sup = []
                        for j in targets:
                            ids = {c["id"] for c in msgs[j].get("tool_calls") or []}
                            if ids & seen or not (
                                ids or (msgs[j].get("content") or "").strip()
                            ):
                                continue
                            seen.update(ids)
                            sup.append(j)
                        if not sup:
                            continue
                        meta = dict(
                            episode_id=key,
                            source_episode_ref=key,
                            split="eval",
                            suite_or_task=a["task"],
                            layout_id=selected[key][0],
                            success=True,
                            success_evidence="success_within_limit",
                            model=a["model"],
                            benchmark=a["benchmark"],
                            seed=a["seed"],
                            mode=a["mode"],
                            window_index=i,
                        )
                        row = dict(
                            uid=f"{key}-{i}", messages=msgs, supervise=sup, meta=meta
                        )
                        if schemas:
                            row["tools"] = schemas
                        rows.append(row)
                    yield key, rows
                    wanted.remove(key)
                    if not wanted:
                        break


if __name__ == "__main__":
    main()
