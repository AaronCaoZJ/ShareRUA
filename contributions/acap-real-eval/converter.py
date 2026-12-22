"""Rebuild acap success traces locally. Python 3.10+, pip install requests Pillow.
Run converter.py --out sample --limit 3 for review or --all for the capped set.
Use --count-only for selection counts without media downloads.
Full conversion may download tens of GB. Never execute recorded code or actions.
Source license: CC-BY-4.0. See submission.json for attribution and selection.
"""

import argparse
import gzip
import hashlib
import json
import re
import shutil
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SOURCE = "acap"
REV = "c67e353cae63b98cc642586cab3c7742476f38ae"
MANIFEST = "8b8c9c7ebaef07c1bdd536d049e42ed97d21512ea592e45eee8cd8095f9946ea"
ROOT = f"https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/resolve/{REV}/sources/{SOURCE}/"
SAMPLE = [
    "oar_acap_b167e032a0a1838071c9",
    "oar_acap_e41dc2ded7df282d772f",
    "oar_acap_dcab319a68bfad3ee208",
]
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


def checked(cache, name, digest):
    path = cache / name
    tmp = path.with_suffix(path.suffix + ".part")
    if not path.is_file():
        with session.get(ROOT + name, stream=True, timeout=150) as r:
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
    return json.loads(scrub(json.dumps(m, ensure_ascii=False)))


def scrub(text):
    # Remove run-specific host identifiers, retaining task API paths.
    text = re.sub(r"/tmp/ace-agent-[A-Za-z0-9_-]+", "/session", text)
    text = re.sub(r"/(?:home|Users|root)/[\w.-]+/", "/session/", text)
    return re.sub(r"/captain/runs/[^/\s]+/[^/\s]+/workspace", "/workspace", text)


def dialogue(events, prompt=None):
    out = []
    if prompt:
        out.append({"role": "system", "content": [{"type": "text", "text": prompt}]})
    pending = []
    timing = []
    for event in events:
        role = event["role"]
        if role not in ("assistant", "tool", "user"):
            continue
        blocks = event.get("content") or []
        if (
            role == "user"
            and blocks
            and blocks[0].get("text", "").strip().startswith("<environment_context>")
            and len(blocks) == 1
        ):
            continue
        if (
            role == "assistant"
            and not event.get("tool_calls")
            and not any(b["type"] == "text" and b["text"].strip() for b in blocks)
        ):
            pending.extend(b for b in blocks if b["type"] == "rationale")
            continue
        if role == "assistant" and pending:
            event = dict(event, content=pending + blocks)
        pending = []
        out.append(event)
        timing.append([event["event_id"], event.get("t_ms")])
    targets = {j for j, e in enumerate(out) if e.get("tool_calls")}
    return out, targets, timing


def windows(a):
    # Agent observations are private to that actor. Never splice a peer's messages into its input.
    interface = a["interface"]
    groups = {}
    for event in a["trajectory"]:
        groups.setdefault(event["source_actor_id"], []).append(event)
    for actor, history in groups.items():
        prompt = (interface.get("actor_instructions") or {}).get(actor)
        events, targets, times = dialogue(history, prompt)
        yield (
            events,
            targets,
            None,
            {
                "source_actor_id": actor,
                "source_timeline": times,
                "context_fidelity": "reconstructed",
            },
        )


def details(a):
    a["task"]
    x = a["extras"]
    src = x["source_index"]
    outcome = x.get("native_outcome") or {}
    if (
        src["outcome"] != "completed"
        or outcome.get("outcome") != "completed"
        or not outcome.get("summary")
    ):
        raise ValueError("Missing completion evidence")
    return f"{src['platform']}/{src['task']}", {
        "outcome_tier": "success_complete",
        "platform": src["platform"],
        "policy": src["policy"],
        "outcome_basis": src["outcome_basis"],
    }


def convert(a):
    uid = a["episode_id"]
    layout, extra = details(a)
    meta = dict(
        episode_id=uid,
        source_episode_ref=a["source"]["native_episode_id"],
        split="eval",
        suite_or_task=a["task"]["name"],
        layout_id=layout,
        success=True,
        success_evidence=a["result"]["origin"],
        model=a["actors"][0].get("model"),
        environment=a["environment"],
        source_split=a["source"].get("split"),
        **extra,
    )
    rows = []
    refs = {}
    seen = set()
    for index, (events, targets, schemas, window_meta) in enumerate(windows(a)):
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
                    re.match(
                        r"(?im)^(?:exit=[1-9]|Traceback \(most recent call last\)|Cell \d+ failed|Script failed)",
                        b.get("text", ""),
                    )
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
        row = {
            "uid": f"{uid}-{index}",
            "messages": messages,
            "supervise": supervise,
            "meta": dict(meta, window_index=index, **window_meta),
        }
        if schemas:
            row["tools"] = schemas
        rows.append(row)
    return rows, refs, layout


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cache", type=Path, default=Path(".oar-cache"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Values up to 3 reproduce the review sample. Larger limits scan in catalog order.",
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="Scan all shards in catalog order, subject to layout caps",
    )
    mode.add_argument(
        "--count-only",
        action="store_true",
        help="Check selection across all episode shards without writing rollouts or fetching media",
    )
    args = ap.parse_args()
    if not args.count_only and args.out is None:
        ap.error("--out is required for conversion")
    if args.count_only:
        args.all = True
    if args.limit < 1:
        ap.error("Use --all or a positive --limit")
    cache = args.cache / SOURCE
    cache.mkdir(parents=True, exist_ok=True)
    out = args.out
    if not args.count_only:
        (out / "frames").mkdir(parents=True, exist_ok=True)
        for name in ["submission.json", "contract.json"]:
            f = Path(__file__).with_name(name)
            if f.is_file() and f.resolve() != (out / name).resolve():
                shutil.copyfile(f, out / name)
    manifest = json.loads(checked(cache, "manifest.json", MANIFEST).read_bytes())
    with gzip.open(checked(cache, "catalog.jsonl.gz", manifest["catalog_sha256"])) as f:
        candidates = {
            r["episode_id"]: r
            for r in map(json.loads, f)
            if r["outcome"] == "success"
            and r.get("image_references", 1) > 0
            and r["recording_scope"] == "complete_episode"
        }
    if not args.all and args.limit <= len(SAMPLE):
        candidates = {key: candidates[key] for key in SAMPLE[: args.limit]}
    wanted = {r["episode_file"] for r in candidates.values()}
    counts = Counter()
    total = 0
    temp = None if args.count_only else out / "rollouts.jsonl.partial"
    seen = set()
    windows_written = capped = 0
    with nullcontext() if temp is None else temp.open("w", encoding="utf8") as dest:
        for pair in manifest["pairs"]:
            if pair["episodes"] not in wanted:
                continue
            path = checked(cache, pair["episodes"], pair["episodes_sha256"])
            with gzip.open(path) as f:
                for line in f:
                    a = json.loads(line)
                    if a["episode_id"] not in candidates:
                        continue
                    uid = a["episode_id"]
                    if (
                        uid in seen
                        or candidates[uid]["episode_file"] != pair["episodes"]
                    ):
                        raise ValueError(f"Duplicate or misplaced episode {uid}")
                    seen.add(uid)
                    if a["result"]["outcome"] != "success":
                        raise ValueError("Catalog mismatch")
                    rows, refs, layout = convert(a)
                    if not rows or not refs:
                        raise ValueError(f"Missing visual interaction in {uid}")
                    # Count source episodes once, even when multiple windows are emitted.
                    if counts[layout] >= CAP:
                        capped += 1
                        continue
                    if dest is not None:
                        frames(cache, out, pair["media"], refs)
                        for row in rows:
                            dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                    windows_written += len(rows)
                    total += 1
                    counts[layout] += 1
                    if not args.all and total >= args.limit:
                        break
            if not args.all and total >= args.limit:
                break
    if not total or (not args.all and total < args.limit):
        raise RuntimeError(f"Only {total} eligible episodes")
    if args.all and seen != candidates.keys():
        raise ValueError(
            f"Missing {len(candidates.keys() - seen)} selected source episodes"
        )
    if temp is not None:
        temp.replace(out / "rollouts.jsonl")
    print(
        json.dumps(
            dict(
                selected=total,
                windows=windows_written,
                over_cap=capped,
                layouts=len(counts),
                max_per_layout=max(counts.values()),
                cap=CAP,
                count_only=args.count_only,
            )
        )
    )


if __name__ == "__main__":
    main()
