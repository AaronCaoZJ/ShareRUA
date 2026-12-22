"""Embodied Playground EP-100 evaluations | Local ShareRUA conversion | CC-BY-4.0
Feng Chen and the Embodied Playground team (HKU, Sharpa, Tsinghua University, Stanford University, UNC Chapel Hill, MIT) published the original data. ShareRUA Maintainers (StarVLA Community) curated the subset, implemented the adapter and validated the sample.
Read the author release directly. The original team uses the OAR file format in its own repository. No external conversion service or mirror is needed.
Python 3.10+. Install with pip install requests Pillow.
Run converter.py --out review for three samples, --all --out data for the capped set.
Use --source-dir PATH to reuse a local author snapshot. --offline prohibits network access.
Keep original terms and attribution. Never execute recorded commands or actions."""

import argparse, csv, hashlib, io, json, os, re, tarfile, shutil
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


SOURCE = "ep100"
REV = "338113834808255139363b58b3e24d73c6e6338b"
ROOT = "https://huggingface.co/datasets/Winniechen2002/Embodied_Playground/resolve/338113834808255139363b58b3e24d73c6e6338b/"
SAMPLE = [
    "ep100-1523b4190f9ef5c922431d9a",
    "ep100-fe71c4080a359305c22aa404",
    "ep100-c8c2b02e307d893e10448171",
]
CAP = 10
EXPECTED_COUNT = 553
ANNOTATED = False
SUBMISSION = {
    "schema_version": "sharerua.submission.v1",
    "slug": "ep100-eval",
    "title": "Embodied Playground EP-100 evaluations",
    "summary": "Agents solve simulated manipulation tasks by running Python and inspecting observations. The converter selects 553 successful visual attempts across 66 EP-100 tasks for evaluation. ShareRUA Maintainers curated this evaluation-only adapter.",
    "benchmark_id": "custom_ep100",
    "contribution_type": "public_dataset_conversion",
    "source_track": "native_agentic",
    "cot_source": "none",
    "dataset_split": "eval",
    "training_eligible": False,
    "contributors": [
        {
            "name": "Feng Chen and the Embodied Playground team",
            "affiliation": "HKU, Sharpa, Tsinghua University, Stanford University, UNC Chapel Hill, MIT",
            "role": "Original data",
        },
        {
            "name": "ShareRUA Maintainers",
            "github": "rua-index",
            "affiliation": "StarVLA Community",
            "role": "Curation, conversion and validation",
        },
    ],
    "hf_dataset_id": "shareRUA/ep100-eval",
    "source_dataset_url": "https://huggingface.co/datasets/Winniechen2002/Embodied_Playground/tree/338113834808255139363b58b3e24d73c6e6338b",
    "license": "CC-BY-4.0",
    "holdout_verified": True,
    "holdout_statement": "All selected trials and their context windows remain in eval. No training rows are exported. Success filtering precludes estimating benchmark success rates.",
    "dataset_meta": {
        "data_origin": "public_dataset_conversion",
        "rollout_method": "ep100-eval",
        "cot_pattern": "code_execution_trace",
        "execution_paradigm": "code_as_policy",
        "trace_fidelity": "offline_converted",
        "success_filter": "success_only",
        "declared_total_episodes": 553,
        "environment": "simulation",
        "source_attribution": "Feng Chen and the Embodied Playground team (HKU, Sharpa, Tsinghua University, Stanford University, UNC Chapel Hill, MIT) published the original data. ShareRUA Maintainers (StarVLA Community) curated the subset, implemented the adapter and validated the sample.",
        "source_dataset_name": "Winniechen2002/Embodied_Playground",
        "source_revision": "338113834808255139363b58b3e24d73c6e6338b",
        "source_project": "https://winniechen2002.github.io/Agent-bench-website/",
        "notes": "Of 1,349 successes, 26 have no observation images. The remaining 1,323 yield 553 selected attempts and 770 over the limit. Each native task name identifies a layout group with at most 10 trials. Run, trial and attempt numbers do not establish a different initial state. The adapter preserves the original evaluation context. Review covers three Hanoi Panda attempts. Keep privileged observations in their original evaluation context. Use the SDK action spec for each task. The contract describes the review sample. The Hub hosts only the adapter, documentation and metadata.",
        "policy_or_agent": "Embodied Playground evaluation agents",
        "task_families": ["EP-100"],
        "upstream_hf_dataset_id": "Winniechen2002/Embodied_Playground",
        "upstream_hf_revision": "338113834808255139363b58b3e24d73c6e6338b",
        "upstream_source_url": "https://huggingface.co/datasets/Winniechen2002/Embodied_Playground/tree/338113834808255139363b58b3e24d73c6e6338b",
    },
}
CONTRACT = {
    "schema_version": "sharerua.contract.v1",
    "embodiment": "Panda in EP-100 Hanoi",
    "execution_paradigm": "code_as_policy",
    "scope": "Review covers three Hanoi Panda attempts. Keep privileged observations in their original evaluation context. Use the SDK action spec for each task. Excludes 26 successes without images.",
    "cameras": [{"id": "python_display", "role": "observation"}],
    "state_spec": {
        "coordinate_frame": "simulator joint space",
        "notes": "The Python gateway returns task-specific observations and displayed images. Refer to the SDK description and the episode action specification.",
        "fields": [
            {
                "name": "observation",
                "unit": "source-defined",
                "description": "The Python gateway returns task-specific observations and displayed images. Refer to the SDK description and the episode action specification.",
            }
        ],
    },
    "action_spec": {
        "coordinate_frame": "simulator joint space",
        "control_mode": "agent_tool_calls",
        "fields": [],
        "notes": "The sample has seven joint targets (offset + 0.5 times action, radians) and a gripper command (negative closes). Control period 1/30 s. Read meta.action_spec for other embodiments.",
        "interface": "Variable-size assistant.tool_calls governed by the supplied function schemas. There is no fixed action vector.",
    },
    "runtime_spec": {
        "action_granularity": "mixed",
        "active_vision_tools": True,
        "helper_api_doc": "Each dialogue carries the tools available to the model. Preserve the original tool definitions and read the system prompt before interpreting commands.",
    },
}
INDEX = "episodes.csv"
HASHES = {
    "oar/ep100-l3-pass2-gpt56sol-high-standard-20261129/00000-cab309b093e2a24d.tar.gz": "cab309b093e2a24d59be9445f2e3964a569bd8b33c06d4a0062f1d2e434d3c3c",
    "oar/ep100-l3-pass2-gpt56sol-high-standard-20261129/00096-9070b13c3fb6ea05.tar.gz": "9070b13c3fb6ea05845936f81266f73efabbc2362845d8fdcff71c8e59fb2bd9",
    "oar/ep100-l3-pass2-gpt56sol-high-standard-20261129/00192-2b58ee66fefc8e0f.tar.gz": "2b58ee66fefc8e0f91ad42d40a011fb210ad3eb4ac4d64d743908ae9ab5626eb",
    "oar/ep100-l3-pass2-gpt56sol-high-standard-20261129/00288-49364a0325d089b8.tar.gz": "49364a0325d089b892482b99a903278a78a2e988c24292f6b568a9d8ced0d2fa",
    "oar/ep100-l3-pass2-gpt56sol-high-standard-20261129/00384-8b8c2929483fa94d.tar.gz": "8b8c2929483fa94d63757e12e24f73d915fe025118a810f571cda1befc6e0a6a",
    "oar/ep100-l3-pass2-gpt56sol-high-standard-20261129/00480-1121102f8946ba98.tar.gz": "1121102f8946ba9863ea02c2a32ea3985b735df2b2fef6128682e722bea97f48",
    "oar/ep100-l3-pass2-gpt56sol-high-standard-20261129/00576-78f1a503170bc949.tar.gz": "78f1a503170bc94995ab9ee76a7476c81bd74ce5fd5e30cdcf3c9bcb880a26aa",
    "oar/ep100-l3-pass2-gpt56sol-high-standard-20261129/00672-1ee358d67dd35437.tar.gz": "1ee358d67dd3543792cf78e47a68cd91c75b93854161458ee729aafe0e696d33",
    "oar/ep100-l3-pass2-gpt62astra-high-standard-20261123/00000-e42556f5b2f22966.tar.gz": "e42556f5b2f22966dad9d4da0e644ff2b1d1f20ae8da5083afb94e1716fb12fc",
    "oar/ep100-l3-pass2-gpt62astra-high-standard-20261123/00096-24ed3b35f68850f1.tar.gz": "24ed3b35f68850f16750dfe1a30779171d2533fc3caa34774185f3df1aab7119",
    "oar/ep100-l3-pass2-gpt62astra-high-standard-20261123/00192-6b07397dc184ff80.tar.gz": "6b07397dc184ff80bf3e1535e67d8e648266e9c7cb7189ba3c61832fe6eabc25",
    "oar/ep100-l3-pass2-gpt62astra-high-standard-20261123/00288-564e4ad39415d3a1.tar.gz": "564e4ad39415d3a10dc26f5f2f67f0a24804a3777756797401bc07ef89165d0c",
    "oar/ep100-l3-pass2-gpt62astra-high-standard-20261123/00384-dc9ecb8e69cd9981.tar.gz": "dc9ecb8e69cd99810714765a1247b0c2348bdbbdd4a6445884130068b24de7bc",
    "oar/ep100-l3-pass2-gpt62astra-high-standard-20261123/00480-23a110b05904dd13.tar.gz": "23a110b05904dd13c25474f491a8567055b961b513b7c654f0cc34175d14010a",
    "oar/ep100-l3-pass2-gpt62astra-high-standard-20261123/00576-8577ddba393df638.tar.gz": "8577ddba393df63813beae1ccd4a42c826049633f5f709b759a9c2568b68d901",
    "oar/ep100-l3-pass2-gpt62astra-low-standard-20261127/00000-f16910d1062dcdbf.tar.gz": "f16910d1062dcdbf3b1e247d355b7840b229bd6405c43a73baa733cd02972d60",
    "oar/ep100-l3-pass2-gpt62astra-low-standard-20261127/00096-6d7bd2b678dd8367.tar.gz": "6d7bd2b678dd8367c7a0fcee7fa4f7b7fe64a8e36c6346ec9d8d0e09f0fa09c7",
    "oar/ep100-l3-pass2-gpt62astra-low-standard-20261127/00192-189dcaba6a54be7f.tar.gz": "189dcaba6a54be7f1dabc60101a2bb1f391955f7523f7d2e225a41a525e2e444",
    "oar/ep100-l3-pass2-gpt62astra-low-standard-20261127/00288-456818ca4c76de57.tar.gz": "456818ca4c76de5789df3b822d80feae7f02377194073dc0d7f2cea131a06265",
    "oar/ep100-l3-pass2-gpt62astra-low-standard-20261127/00384-9c51e8f5aac12a82.tar.gz": "9c51e8f5aac12a82db1e34504c8d973cdc61ed463985ec5b00fdd220f55f2020",
    "oar/ep100-l3-pass2-gpt62astra-low-standard-20261127/00480-1f259b515885c7ce.tar.gz": "1f259b515885c7ce681862fa0adc74c45158de0d1e8c27283d6d6884315319b6",
    "oar/ep100-l3-pass2-gpt62astra-low-standard-20261127/00576-b74557c61885c53e.tar.gz": "b74557c61885c53e1188b26bf16ce0c8ba75b768a3fd25ac722e62a8288ec9dc",
    "oar/ep100-l3-pass2-gpt62astra-low-standard-20261127/00672-d91c7d0de8acac56.tar.gz": "d91c7d0de8acac565992b03424da404519a6a6088d36405272455c15e5ab9ec3",
    "oar/ep100-l3-pass2-gpt62astra-medium-standard-20261128/00000-62ca7786ecdf2a5c.tar.gz": "62ca7786ecdf2a5cb099b584c12d96d80ea9783e4f8f3a978f3d5ad28976a5d6",
    "oar/ep100-l3-pass2-gpt62astra-medium-standard-20261128/00096-381b64899d37f6d5.tar.gz": "381b64899d37f6d5b58c085622023c37c0edb9df3bffa42d3864759d2fd366ea",
    "oar/ep100-l3-pass2-gpt62astra-medium-standard-20261128/00192-f9dc13303543d5d0.tar.gz": "f9dc13303543d5d06879572c097bbf8c98ad96cb3b7ab4e1ede6baa5600f9a03",
    "oar/ep100-l3-pass2-gpt62astra-medium-standard-20261128/00288-5496f672b5b26944.tar.gz": "5496f672b5b269447629d6199e819efcde901ad7f5888bfdeb33512238f3676e",
    "oar/ep100-l3-pass2-gpt62astra-medium-standard-20261128/00384-0839c92dbed1eca6.tar.gz": "0839c92dbed1eca6bfbef0418a6f3dc27a7826d90f8f812f3e67e9112c49a200",
    "oar/ep100-l3-pass2-gpt62astra-medium-standard-20261128/00480-b45575b47d39945d.tar.gz": "b45575b47d39945d1baa42b584d3edae5a6d39176a96e67af24c3ffb56456d49",
    "oar/ep100-l3-pass2-gpt62astra-medium-standard-20261128/00576-f3366d806bb2cc3a.tar.gz": "f3366d806bb2cc3a1a283336468d34af0f8cccb31178e2791c285a2242e28159",
    "oar/ep100-l3-pass2-gpt62astra-medium-standard-20261128/00672-fef76443f842a54f.tar.gz": "fef76443f842a54fb223099aac12439827b0fb83134c1b4dea3a2553e7d8e7bd",
    "oar/ep100-l3-pass2-gpt62astra-xhigh-standard-20261202/00000-1b8ad9c448d897b7.tar.gz": "1b8ad9c448d897b7b9b36f8ede41ccff959c5dd4e9b23b22b1e9ef66f86cc970",
    "oar/ep100-l3-pass2-gpt62astra-xhigh-standard-20261202/00096-f5932b9f244d81ff.tar.gz": "f5932b9f244d81ff1c758ed9fecaa75fec25975fb7eae2ba99a3d9be926bfccf",
    "oar/ep100-l3-pass2-gpt62astra-xhigh-standard-20261202/00192-fdaef84250129df0.tar.gz": "fdaef84250129df0754d2a0101e84eff665f449129cceacb57f44132441467c2",
    "oar/ep100-l3-pass2-gpt62astra-xhigh-standard-20261202/00288-b504d2f38ab2d18e.tar.gz": "b504d2f38ab2d18e53adcaabcae3af3f1c9f16d6a16f50e070405a716abd95c2",
    "oar/ep100-l3-pass2-gpt62astra-xhigh-standard-20261202/00384-f5d777e2757cffbd.tar.gz": "f5d777e2757cffbdc08aa92b5294e55867c56c7fd9747717fd6f37d93af0ddbe",
    "oar/ep100-l3-pass2-gpt62astra-xhigh-standard-20261202/00480-aca2ba250503134e.tar.gz": "aca2ba250503134e22dada40468a4cc3612fa30d30c727b7099ca38c2828211c",
    "oar/ep100-l3-pass2-gpt62astra-xhigh-standard-20261202/00576-307d94dcf51aa5f1.tar.gz": "307d94dcf51aa5f11ecdd62f328cca92ca2862093e8acfbe3e286aa7c552624d",
    "oar/ep100-l3-pass2-gpt62sol-high-standard-20261122/00000-02945f9f40d6362c.tar.gz": "02945f9f40d6362ce115d9afbfbef2beec758d5a01781c0e733bde8d613bf659",
    "oar/ep100-l3-pass2-gpt62sol-high-standard-20261122/00096-0ee7376912dcb8c8.tar.gz": "0ee7376912dcb8c8dafe8ebc0505a6b3370236907f755ead3f95762a690cdcd2",
    "oar/ep100-l3-pass2-gpt62sol-high-standard-20261122/00192-72d98c1bae728293.tar.gz": "72d98c1bae728293b865d27a577be1d3fb3693e29185cb7ec64e41e8648c2c97",
    "oar/ep100-l3-pass2-gpt62sol-high-standard-20261122/00288-43d69c553f845dc2.tar.gz": "43d69c553f845dc2b2c0668f079edd3ec4283f37ee62307484235ceea8a1cfa6",
    "oar/ep100-l3-pass2-gpt62sol-high-standard-20261122/00384-61700092e1d3326d.tar.gz": "61700092e1d3326dfa1003c4767a1761807cb8b3c71351416d35a0ee1bb3216a",
    "oar/ep100-l3-pass2-gpt62sol-high-standard-20261122/00480-12428b139c706f58.tar.gz": "12428b139c706f585c571fc55ac52d78bf4360f02d7e157c118b148b17a3da94",
    "oar/ep100-l3-pass2-gpt62sol-high-standard-20261122/00576-eb5c42d7f83e8a81.tar.gz": "eb5c42d7f83e8a8150ee9e8dcd9afddf68c50b49f148a0870257b8ef68bdb6b1",
    "oar/ep100-l3-pass2-gpt62sol-low-standard-20261127/00000-4c7cfcecbb4703a4.tar.gz": "4c7cfcecbb4703a431a840a0393d025a0a315a1d6886f9472878d6cde2b82af5",
    "oar/ep100-l3-pass2-gpt62sol-low-standard-20261127/00096-dd708a6eda309d03.tar.gz": "dd708a6eda309d031f0872e03f7c6d70a5433e96716b4398e322dc3b74aa68c0",
    "oar/ep100-l3-pass2-gpt62sol-low-standard-20261127/00192-532490d8d046f6ac.tar.gz": "532490d8d046f6ac35ad7f84148aa21ea8a501bbb735c8029fb8b27e394641ca",
    "oar/ep100-l3-pass2-gpt62sol-low-standard-20261127/00288-ad0c450d82dbb4e5.tar.gz": "ad0c450d82dbb4e5bcc8ad785206819cdc03b7748892a64bd2fdc82d1a4aae8e",
    "oar/ep100-l3-pass2-gpt62sol-low-standard-20261127/00384-88f0187591bd47d3.tar.gz": "88f0187591bd47d3e52d9924cdda5d2c49d68a30f5e9a4f8acd08e4f8c30de83",
    "oar/ep100-l3-pass2-gpt62sol-low-standard-20261127/00480-a5ff9eb70f046436.tar.gz": "a5ff9eb70f046436df305613d89e5253523e6548f4d2f776783032ad89ad5609",
    "oar/ep100-l3-pass2-gpt62sol-low-standard-20261127/00576-6b56689a8c7cb1a3.tar.gz": "6b56689a8c7cb1a3ce4d6a2ec88c6a46e0e638c0c7216615bdab67e8999e01f1",
    "oar/ep100-l3-pass2-gpt62sol-medium-standard-20261128/00000-7c9f1be095331f67.tar.gz": "7c9f1be095331f6720a62687354fb27c7652606194b3bad9ee66f11a70f9393e",
    "oar/ep100-l3-pass2-gpt62sol-medium-standard-20261128/00096-85aad7f44de3d54c.tar.gz": "85aad7f44de3d54ca5ca937d6130e82787023fe29d64b24988ca4eac65a053a2",
    "oar/ep100-l3-pass2-gpt62sol-medium-standard-20261128/00192-e6a70da81cfba07d.tar.gz": "e6a70da81cfba07dc557ad9e614e708b7e69113e0da95ac4f014e82756893243",
    "oar/ep100-l3-pass2-gpt62sol-medium-standard-20261128/00288-8d679fecda1dc372.tar.gz": "8d679fecda1dc372cbd8f7c2c45bc591c4cb4a7142d4745c21d47cacf0d8e731",
    "oar/ep100-l3-pass2-gpt62sol-medium-standard-20261128/00384-1b2fd4ad2ee1e604.tar.gz": "1b2fd4ad2ee1e604d1dce0b37901df8cb02fc76e60635f13f3d9c8060fadd01e",
    "oar/ep100-l3-pass2-gpt62sol-medium-standard-20261128/00480-2d7e2afdc67dc881.tar.gz": "2d7e2afdc67dc88144157ed86aa546f5d88d4d11c6b83597e4b097c57a9362c8",
    "oar/ep100-l3-pass2-gpt62sol-medium-standard-20261128/00576-94fe4e52935b2913.tar.gz": "94fe4e52935b29134dcb8a67ca827181f0a9978bc7f05f2c57bcf1ad4daa26bc",
    "oar/ep100-l3-pass2-gpt62sol-xhigh-standard-20261202/00000-d4bfdee7f5ea6042.tar.gz": "d4bfdee7f5ea60424e8b53f4b343a30e1d452ccfd489023134f26293662d596a",
    "oar/ep100-l3-pass2-gpt62sol-xhigh-standard-20261202/00096-d48a2bdf8f279658.tar.gz": "d48a2bdf8f2796587b3a496db52365d2adf78f2497885315449684a64813720f",
    "oar/ep100-l3-pass2-gpt62sol-xhigh-standard-20261202/00192-75e4125688381a91.tar.gz": "75e4125688381a9175836930deb9c11b267e1ba54d9be23ef28c80e0e9618868",
    "oar/ep100-l3-pass2-gpt62sol-xhigh-standard-20261202/00288-7d5c4c01207a3043.tar.gz": "7d5c4c01207a3043fd2576d31b9ba406ce2d7224ed6e984a3fc13bd5be5649f5",
    "oar/ep100-l3-pass2-gpt62sol-xhigh-standard-20261202/00384-e40723ce7b6ad63f.tar.gz": "e40723ce7b6ad63fa6ab3ac38f951f7abae935474dcd673539209b4e25ff9a0b",
    "oar/ep100-l3-pass2-gpt62sol-xhigh-standard-20261202/00480-13678591caeb0c0b.tar.gz": "13678591caeb0c0b22f540915b89cea8aea544341ff544d9c33f0d21cfb1a7f8",
    "oar/ep100-l3-pass2-gpt62sol-xhigh-standard-20261202/00576-9560594010f0a6c0.tar.gz": "9560594010f0a6c0c7bc087cb7771cfbc08cd7cafc97862a055bba40857d798f",
    "oar/ep100-l3-pass2-gpt63astra-high-standard-20261214/00000-88aa5f0bc457a860.tar.gz": "88aa5f0bc457a860ab2f9e23aea1863726f63df0fa2a46a4ce9574bc3a1c0dce",
    "oar/ep100-l3-pass2-gpt63astra-high-standard-20261214/00096-d90a1106ef75d3d5.tar.gz": "d90a1106ef75d3d59895d9a67b3cff033ca605d0f2e522a01460fbb3c55651a1",
    "oar/ep100-l3-pass2-gpt63astra-high-standard-20261214/00192-655850c4eff48e7a.tar.gz": "655850c4eff48e7af88959a0db0ada7b574932b4ddaaee465aa4ac3c0c352865",
    "oar/ep100-l3-pass2-gpt63astra-high-standard-20261214/00288-e62354ac5cd744d7.tar.gz": "e62354ac5cd744d716e159d2cef7d12d5dae62eac1c70b9516d910fa06dd1c87",
    "oar/ep100-l3-pass2-gpt63astra-high-standard-20261214/00384-c6ef5f47cb1641e2.tar.gz": "c6ef5f47cb1641e2d50334eb035741b5296d340ed548a0e7d6fd0819ced447c9",
    "oar/ep100-l3-pass2-gpt63astra-high-standard-20261214/00480-d3348adc8e0adbc7.tar.gz": "d3348adc8e0adbc718bdab5cd4fc0d8b3345b89b64576b84cddc4dccc6b4eec5",
    "oar/ep100-l3-pass2-gpt63astra-high-standard-20261214/00576-0fa4eefb3dedfdd2.tar.gz": "0fa4eefb3dedfdd24e515fae9e5cf70a6067b10b9ea459fd9039dbdee5e622fd",
    "oar/ep100-l3-pass2-sol-high-four-repaired-20261122/00000-f8f763daf37c9793.tar.gz": "f8f763daf37c9793640bb8c3ea41a1607f4d387b808d4e20bd6cff6a80ff4cea",
    "oar/ep100-l3-pass2-terra-high-standard-20261113/00000-ce73fe5a8ec91c71.tar.gz": "ce73fe5a8ec91c71e477af1a313120e43a2bcbd1b9971addc25542792fe25ada",
    "oar/ep100-l3-pass2-terra-high-standard-20261113/00096-2cf1acbcbdc1a660.tar.gz": "2cf1acbcbdc1a66034e0e7b58fc3bff350785270fc7d765e95234c1da5de4250",
    "oar/ep100-l3-pass2-terra-high-standard-20261113/00192-c8cd0de7657a95b2.tar.gz": "c8cd0de7657a95b24466b0a4fb8d8a6952e5fc81160802c5417f61bb0e8fd5a7",
    "oar/ep100-l3-pass2-terra-high-standard-20261113/00288-d380feff481ca9f7.tar.gz": "d380feff481ca9f779944048ba4b33d897d22d41b86bdde046b56e419913bf94",
    "oar/ep100-l3-pass2-terra-high-standard-20261113/00384-1d0db017295065b9.tar.gz": "1d0db017295065b9771833aba5aec8bd0ea2ed627beb68f028172f4feb6d408a",
    "oar/ep100-l3-pass2-terra-high-standard-20261113/00480-4a716b5b78858498.tar.gz": "4a716b5b78858498fbdc0bcbb16d0e1923b0842d0a0812acb362e56655f5918f",
    "oar/ep100-l3-pass2-terra-high-standard-20261113/00576-007a02db1257e565.tar.gz": "007a02db1257e56562ca5fdbb5a6921362a9e2f388cf7dde190b14fa522a314a",
    "oar/ep100-l3-pass2-terra-high-standard-20261113/00672-016afbbc2f1d9a67.tar.gz": "016afbbc2f1d9a67c566d20c7b1f813fd824d8de8a5dcf7528a1979d651fca85",
    "episodes.csv": "36fe0e625ec41b8cba35eaa31a7e0ff718f6f7d7b5c267bd72b338f3a6ec2ca4",
    "action_specs.json": "72476f8a005d35b89e7ff581cc5aff8ed1a8f80e67e3637f11acf66cf92d3d34",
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


def windows(a):
    prompt = a["interface"].get("system_prompt")
    events = (
        [{"role": "system", "content": [{"type": "text", "text": prompt}]}]
        if prompt
        else []
    )
    events += [e for e in a["trajectory"] if e["role"] in ("user", "assistant", "tool")]
    targets = {j for j, e in enumerate(events) if e["role"] == "assistant"}
    yield events, targets, a["interface"].get("tools")


def details(a, specs):
    t = a["task"]
    x = a["extras"]
    key = x["ep100"]["action_spec_id"]
    return t["name"], dict(
        run=a["source"]["run"],
        action_spec_id=key,
        action_spec=specs[key],
        context="reconstructed",
    )


def convert(a, specs):
    uid = a["episode_id"]
    layout, extra = details(a, specs)
    meta = dict(
        episode_id=uid,
        source_episode_ref=a["source"]["native_episode_id"],
        split="eval",
        suite_or_task=a["task"]["name"],
        layout_id=layout,
        success=True,
        success_evidence=str(a["result"]["origin"]),
        model=a["actors"][0].get("model"),
        environment=a["environment"],
        **extra,
    )
    rows = []
    refs = {}
    seen = set()
    for index, (events, targets, schemas) in enumerate(windows(a)):
        ids = {}
        local = {}
        messages = [message(e, local, ids) for e in events]
        if not local:
            continue
        failed = {
            e.get("tool_call_id")
            for e in events
            if e.get("execution_status") in ("error", "failed", "rejected", "blocked")
            or (
                e["role"] == "tool"
                and any(
                    re.match(r"exit=[1-9]", b.get("text", ""))
                    for b in e.get("content", [])
                )
            )
        }
        supervise = []
        for j in sorted(targets):
            calls = {c["id"] for c in messages[j].get("tool_calls", [])}
            if calls & (seen | failed):
                continue
            if not calls and not messages[j]["content"].strip():
                continue
            supervise.append(j)
            seen.update(calls)
        if not supervise:
            continue
        refs.update(local)
        row = dict(
            uid=f"{uid}-{index}",
            messages=messages,
            supervise=supervise,
            meta=dict(meta, window_index=index),
        )
        if schemas:
            row["tools"] = schemas
        rows.append(row)
    return rows, refs, layout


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
        groups[a.get("oar_archive", "episodes.tar")][a["episode_id"]] = key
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
