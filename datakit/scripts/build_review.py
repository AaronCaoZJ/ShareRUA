"""Build standalone offline trajectory previews."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import mimetypes
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datakit.scripts.validate import compute_action_dim, hf_preview_filename, parse_action_json, resolve_dataset_dir, split_assistant_content

_SIPS_BIN = shutil.which("sips")
DEFAULT_MAX_REVIEW_TURNS = 20


def encode_preview_image_bytes(
    raw_bytes: bytes,
    rel_hint: str = "frame.jpg",
    max_side: int = 448,
    quality: int = 76,
) -> str:
    """Encode raw image bytes as a compact JPEG data URI for offline HTML review."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except ImportError:
        pass

    mime, _ = mimetypes.guess_type(rel_hint)
    mime = mime or "image/jpeg"
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def encode_preview_image(image_path: Path, max_side: int = 448, quality: int = 76) -> str:
    """Encode an image as a compact JPEG data URI for offline HTML review."""
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except ImportError:
        pass

    # Zero-dependency macOS fallback using built-in `sips` to resize HD PNGs for the standalone preview
    if _SIPS_BIN and image_path.stat().st_size > 40_000:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                out_jpg = Path(tmpdir) / "thumb.jpg"
                proc = subprocess.run(
                    [
                        _SIPS_BIN,
                        "-Z",
                        str(max_side),
                        "-s",
                        "format",
                        "jpeg",
                        "-s",
                        "formatOptions",
                        str(quality),
                        str(image_path),
                        "--out",
                        str(out_jpg),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15,
                    check=False,
                )
                if proc.returncode == 0 and out_jpg.exists() and out_jpg.stat().st_size > 0:
                    b64 = base64.b64encode(out_jpg.read_bytes()).decode("ascii")
                    return f"data:image/jpeg;base64,{b64}"
        except Exception:
            pass

    return encode_preview_image_bytes(image_path.read_bytes(), str(image_path), max_side=max_side, quality=quality)


def _select_review_indices(
    strata_keys: list[tuple[str, str, str]],
    max_episodes: int,
    seed: int | None = None,
) -> list[int]:
    """Randomly sample up to max_episodes across distinct (split, outcome_tier, task) strata."""
    total = len(strata_keys)
    if total <= max_episodes:
        return list(range(total))

    rng = random.Random(seed)
    strata: dict[tuple[str, str, str], list[int]] = {}
    for idx, key in enumerate(strata_keys):
        strata.setdefault(key, []).append(idx)
    for idxs in strata.values():
        rng.shuffle(idxs)

    # First ensure every distinct (split, outcome_tier) pair gets at least one random episode
    picked: list[int] = []
    picked_set: set[int] = set()
    tier_buckets: dict[tuple[str, str], list[int]] = {}
    for (sp, ot, _), idxs in strata.items():
        tier_buckets.setdefault((sp, ot), []).extend(idxs)
    if len(tier_buckets) > 1:
        tier_keys = list(tier_buckets.keys())
        rng.shuffle(tier_keys)
        for tk in tier_keys:
            candidates = tier_buckets[tk]
            choice = rng.choice(candidates)
            if len(picked) < max_episodes and choice not in picked_set:
                picked.append(choice)
                picked_set.add(choice)

    # Then round-robin across randomly ordered (split, outcome_tier, task) strata
    strata_order = list(strata.keys())
    rng.shuffle(strata_order)
    cursors = {k: 0 for k in strata_order}
    while len(picked) < max_episodes:
        progressed = False
        for k in strata_order:
            idxs = strata[k]
            while cursors[k] < len(idxs) and idxs[cursors[k]] in picked_set:
                cursors[k] += 1
            if cursors[k] < len(idxs):
                idx = idxs[cursors[k]]
                cursors[k] += 1
                picked.append(idx)
                picked_set.add(idx)
                progressed = True
                if len(picked) >= max_episodes:
                    break
        if not progressed:
            break

    picked.sort()
    return picked


def _select_review_episodes(
    raw_rows: list[dict[str, Any]],
    max_episodes: int,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Stratified-random sample up to max_episodes across distinct (split, outcome_tier, task) strata."""
    keys = []
    for row in raw_rows:
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        keys.append(
            (
                str(meta.get("split") or ""),
                str(meta.get("outcome_tier") or ""),
                str(meta.get("suite_or_task") or meta.get("task") or ""),
            )
        )
    return [raw_rows[i] for i in _select_review_indices(keys, max_episodes, seed=seed)]


def _stream_select_review_episodes(
    rollouts_path: Path,
    max_episodes: int,
    seed: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Two-pass streaming stratified-random episode sampler: O(max_episodes) RAM even on multi-GB rollouts.jsonl."""
    strata_keys: list[tuple[str, str, str]] = []
    with rollouts_path.open("r", encoding="utf-8") as stream:
        for raw in stream:
            if not raw.strip():
                continue
            row = json.loads(raw)
            meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
            strata_keys.append(
                (
                    str(meta.get("split") or ""),
                    str(meta.get("outcome_tier") or ""),
                    str(meta.get("suite_or_task") or meta.get("task") or ""),
                )
            )
    total_episodes = len(strata_keys)
    if total_episodes == 0:
        return [], 0

    picked_set = set(_select_review_indices(strata_keys, max_episodes, seed=seed))
    selected: list[dict[str, Any]] = []
    ep_idx = 0
    with rollouts_path.open("r", encoding="utf-8") as stream:
        for raw in stream:
            if not raw.strip():
                continue
            if ep_idx in picked_set:
                selected.append(json.loads(raw))
                if len(selected) == len(picked_set):
                    break
            ep_idx += 1
    return selected, total_episodes


def _stream_select_parquet_review_episodes(
    dataset_dir: Path,
    max_episodes: int,
    seed: int | None = None,
) -> tuple[list[tuple[dict[str, Any], dict[str, bytes]]], int]:
    """Two-pass streaming stratified sampler over data/*.parquet (reads only scalar cols in pass 1)."""
    from datakit.scripts.parquet_io import _require_pyarrow, decode_parquet_row, find_parquet_shards

    _, pq = _require_pyarrow()
    shards = find_parquet_shards(dataset_dir)
    if not shards:
        return [], 0

    strata_keys: list[tuple[str, str, str]] = []
    shard_counts: list[tuple[Path, int]] = []
    for shard in shards:
        pf = pq.ParquetFile(shard)
        cols = [c for c in ("split", "outcome_tier", "suite_or_task", "meta_json") if c in pf.schema.names]
        count = 0
        for batch in pf.iter_batches(batch_size=256, columns=cols or None):
            for rec in batch.to_pylist():
                meta = {}
                if isinstance(rec.get("meta_json"), str) and rec["meta_json"].strip():
                    try:
                        meta = json.loads(rec["meta_json"])
                    except Exception:
                        meta = {}
                strata_keys.append(
                    (
                        str(rec.get("split") or meta.get("split") or ""),
                        str(rec.get("outcome_tier") or meta.get("outcome_tier") or ""),
                        str(rec.get("suite_or_task") or meta.get("suite_or_task") or meta.get("task") or ""),
                    )
                )
                count += 1
        shard_counts.append((shard, count))

    total_episodes = len(strata_keys)
    if total_episodes == 0:
        return [], 0

    picked_set = set(_select_review_indices(strata_keys, max_episodes, seed=seed))
    selected: list[tuple[dict[str, Any], dict[str, bytes]]] = []
    global_idx = 0
    for shard, count in shard_counts:
        shard_range = range(global_idx, global_idx + count)
        if not any(i in picked_set for i in shard_range):
            global_idx += count
            continue
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=32):
            for rec in batch.to_pylist():
                if global_idx in picked_set:
                    ep_row, img_pairs = decode_parquet_row(rec, write_images_root=None)
                    selected.append((ep_row, dict(img_pairs)))
                    if len(selected) == len(picked_set):
                        return selected, total_episodes
                global_idx += 1
    return selected, total_episodes


def _sample_turn_indices(total_turns: int, max_turns: int) -> list[int]:
    """Evenly sample up to max_turns indices while always preserving Turn 1 and the Final Turn."""
    if max_turns <= 0 or total_turns <= max_turns:
        return list(range(total_turns))
    if max_turns == 1:
        return [0]
    step = (total_turns - 1) / float(max_turns - 1)
    indices = sorted({round(i * step) for i in range(max_turns)})
    if indices[0] != 0:
        indices[0] = 0
    if indices[-1] != total_turns - 1:
        indices[-1] = total_turns - 1
    return indices


def extract_episode_payload(
    row: dict[str, Any],
    dataset_dir: Path,
    camera_names: list[str],
    max_turns: int = DEFAULT_MAX_REVIEW_TURNS,
    embedded_images: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    messages = row.get("messages", [])
    assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    supervised_set = set(row.get("supervise", assistant_indices))

    system_prompts = [
        m.get("content", "")
        for m in messages
        if m.get("role") == "system" and isinstance(m.get("content"), str)
    ]
    system_text = "\n\n".join(p.strip() for p in system_prompts if p.strip())

    turns: list[dict[str, Any]] = []
    pending_user_texts: list[str] = []
    pending_images: list[dict[str, str]] = []
    pending_user_raw: list[dict[str, Any]] = []

    for msg_idx, msg in enumerate(messages):
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            pending_user_raw.append(msg)
            if isinstance(content, str):
                if content.strip():
                    pending_user_texts.append(content.strip())
            elif isinstance(content, list):
                cam_cursor = 0
                for block in content:
                    if block.get("type") == "text" and block.get("text", "").strip():
                        pending_user_texts.append(block["text"].strip())
                    elif block.get("type") == "image":
                        rel = block["image"]
                        cam_label = (
                            camera_names[cam_cursor]
                            if cam_cursor < len(camera_names)
                            else Path(rel).stem
                        )
                        cam_cursor += 1
                        pending_images.append({"camera": cam_label, "path": rel})
        elif role == "assistant":
            raw_reply = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            rationale, action_str = split_assistant_content(raw_reply)
            parsed_action = parse_action_json(action_str)
            pretty_action = (
                json.dumps(parsed_action, indent=2, ensure_ascii=False)
                if parsed_action is not None
                else action_str
            )

            turns.append(
                {
                    "turn_number": len(turns) + 1,
                    "assistant_msg_index": msg_idx,
                    "supervised": msg_idx in supervised_set,
                    "user_text": "\n\n".join(pending_user_texts) if pending_user_texts else "(No text in user turn)",
                    "images": pending_images,
                    "rationale": rationale,
                    "rationale_words": len(rationale.split()) if rationale else 0,
                    "action": pretty_action,
                    "raw_messages": pending_user_raw + [msg],
                }
            )
            pending_user_texts = []
            pending_images = []
            pending_user_raw = []

    total_turns = len(turns)
    total_supervised_turns = sum(1 for t in turns if t["supervised"])
    sampled_indices = _sample_turn_indices(total_turns, max_turns)
    sampled_turns = [turns[i] for i in sampled_indices]

    # Encode only the images in sampled turns (in parallel) to keep build speed fast and review.html compact
    unique_rels = list({im["path"] for t in sampled_turns for im in t["images"]})
    encoded_cache: dict[str, str] = {}
    if unique_rels:
        def _encode_rel(rel: str) -> tuple[str, str]:
            if embedded_images is not None and rel in embedded_images:
                return rel, encode_preview_image_bytes(embedded_images[rel], rel)
            return rel, encode_preview_image(dataset_dir / rel)

        workers = min(8, max(1, os.cpu_count() or 4), len(unique_rels))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = pool.map(_encode_rel, unique_rels)
                for rel, data_uri in results:
                    encoded_cache[rel] = data_uri
        else:
            for rel in unique_rels:
                _, data_uri = _encode_rel(rel)
                encoded_cache[rel] = data_uri
        for t in sampled_turns:
            for im in t["images"]:
                im["data"] = encoded_cache[im["path"]]

    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    task_hint = meta.get("suite_or_task") or meta.get("task") or ""
    if not task_hint and system_text:
        first_line = system_text.splitlines()[0]
        task_hint = first_line[:96]

    return {
        "uid": row["uid"],
        "task": task_hint or row["uid"],
        "system": system_text,
        "meta": meta,
        "num_turns": total_turns,
        "total_turns": total_turns,
        "turns_sampled": len(sampled_turns),
        "supervised_turns": total_supervised_turns,
        "turns": sampled_turns,
    }


REVIEW_HTML_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__PAGE_TITLE__ · ShareRUA 轨迹交互检视面板</title>
<style>
:root{
  --page:#f7f8fb; --card:#ffffff; --surface:#f2f4f9;
  --ink:#141b2d; --ink2:#4a5568; --muted:#778295;
  --ring:#e1e6ef; --blue:#2563eb; --blue-wash:#edf3ff;
  --green:#0d7a52; --green-wash:#e3f6ee; --amber:#b45309; --amber-wash:#fef3c7;
  --red:#c53030; --red-wash:#fde8e8;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.65 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
button,a{font:inherit}
button{cursor:pointer}
button:disabled{opacity:.42;cursor:default}
header{background:#fff;border-bottom:1px solid var(--ring);padding:16px 26px;position:sticky;top:0;z-index:20}
body.embedded header{position:static;padding:10px 20px;background:#fbfcfe}
body.embedded header h1{display:none}
body.embedded header .sub{margin-top:0;color:var(--ink2)}
body.embedded main{padding:16px 20px 36px}
.header-inner{max-width:1440px;margin:0 auto;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px}
header h1{font-size:19px;margin:0;letter-spacing:-.01em}
header .sub{font-size:12.5px;color:var(--muted);margin-top:2px}
.badges{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.badge{display:inline-flex;align-items:center;gap:4px;padding:3px 10px;border-radius:99px;font-size:12px;font-weight:600;background:var(--surface);color:var(--ink2)}
.badge.uid-chip{display:inline-block;max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;vertical-align:middle}
.badge.ok{background:var(--green-wash);color:var(--green)}
.badge.blue{background:var(--blue-wash);color:var(--blue)}
.badge.warn{background:var(--amber-wash);color:var(--amber)}
.badge.bad{background:var(--red-wash);color:var(--red)}
main{max-width:1440px;margin:0 auto;padding:20px 26px 56px}
.stats{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin-bottom:18px}
@media(max-width:980px){.stats{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media(max-width:600px){.stats{grid-template-columns:repeat(2,minmax(0,1fr))}}
.tile{
  background:var(--card);border:1px solid var(--ring);border-radius:12px;padding:13px 12px;
  text-align:center;display:flex;flex-direction:column;justify-content:center;align-items:center;
}
.tile .v{font-size:21px;font-weight:750;color:var(--blue);line-height:1.25;word-break:break-word}
.tile .k{font-size:12px;color:var(--ink2);margin-top:4px;line-height:1.4}
.layout{display:grid;grid-template-columns:280px minmax(0,1fr);gap:18px;align-items:start}
@media(max-width:980px){.layout{grid-template-columns:1fr}}
.elist{background:var(--card);border:1px solid var(--ring);border-radius:13px;padding:10px;max-height:780px;overflow-y:auto;display:flex;flex-direction:column;gap:8px}
.ecard{border:1px solid var(--ring);background:#fff;border-radius:10px;padding:10px 12px;text-align:left;transition:all .14s;width:100%}
.ecard:hover{border-color:var(--blue)}
.ecard.on{background:var(--blue-wash);border-color:var(--blue)}
.ecard .top{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:11px;font-weight:700;color:var(--muted);margin-bottom:4px;font-family:var(--mono)}
.ecard .ep-uid{min-width:0;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ecard .ep-turns{flex-shrink:0;white-space:nowrap}
#epUidPop{
  position:fixed;z-index:60;display:none;max-width:min(560px,88vw);
  padding:6px 10px;border-radius:8px;background:#fff;border:1px solid #93c5fd;
  box-shadow:0 8px 24px rgba(15,23,42,.14);color:var(--ink);
  font:600 11.8px/1.45 var(--mono);word-break:break-all;
  user-select:text;-webkit-user-select:text;cursor:text;
}
#epUidPop.open{display:block}
.ecard .title{font-size:13px;font-weight:650;color:var(--ink);display:block;margin-bottom:3px;word-break:break-word}
.ecard .meta{font-size:11.5px;color:var(--ink2)}
.viewer{background:var(--card);border:1px solid var(--ring);border-radius:13px;padding:18px;min-width:0}
.vhead{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px}
.ctrls{display:flex;gap:7px;align-items:center;flex-wrap:wrap;flex-shrink:0}
.btn{font-size:12.5px;padding:5px 12px;border-radius:8px;border:1px solid var(--ring);background:#fff;color:var(--ink)}
.btn:hover:not(:disabled){border-color:var(--blue);color:var(--blue)}
.btn.pri{background:var(--blue);border-color:var(--blue);color:#fff}
.btn.pri:hover{color:#fff;filter:brightness(1.06)}
.strip{display:flex;gap:5px;flex-wrap:wrap;margin:0 0 14px;padding-bottom:12px;border-bottom:1px solid var(--ring)}
.strip button{border:1px solid var(--ring);min-width:30px;height:28px;padding:0 7px;border-radius:6px;font:600 12px var(--mono);background:var(--surface);color:var(--ink2)}
.strip button.sup{border-color:#bfd4fe}
.strip button.on{background:var(--blue);border-color:var(--blue);color:#fff}
.io-grid{display:grid;grid-template-columns:minmax(0,1.04fr) minmax(0,0.96fr);gap:16px;align-items:stretch}
@media(max-width:960px){.io-grid{grid-template-columns:1fr}}
.panel{border:1px solid var(--ring);border-radius:11px;overflow:hidden;background:#fff;min-width:0;display:flex;flex-direction:column}
.panel-head{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:10px 13px;border-bottom:1px solid var(--ring);background:#f8f9fc}
.panel-head.asst{background:#f3f7ff}
.role-pill{font:700 11px var(--mono);padding:2px 8px;border-radius:5px;background:#e6eaf2;color:var(--ink)}
.panel-head.asst .role-pill{background:#dbeafe;color:#1d4ed8}
.panel-body{padding:13px;flex:1}
.lbl{font-size:11px;font-weight:700;color:var(--muted);letter-spacing:.04em;text-transform:uppercase;margin:12px 0 5px}
.lbl:first-child{margin-top:0}
.cams{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}
.cams.single{grid-template-columns:1fr}
.cams.odd figure:last-child{grid-column:1/-1}
.cams figure{margin:0;background:var(--surface);border:1px solid var(--ring);border-radius:9px;padding:6px;text-align:center}
.cams img{width:100%;max-height:240px;object-fit:contain;border-radius:6px;display:block;margin:0 auto;cursor:zoom-in;background:#0f172a}
.cams figcaption{font:11.5px var(--mono);color:var(--ink2);margin-top:5px}
pre.box{margin:0;white-space:pre-wrap;word-break:break-word;font:12px/1.6 var(--mono);padding:10px 12px;border-radius:8px;background:var(--surface);border:1px solid var(--ring);color:var(--ink)}
pre.box.sys{background:#fafafa;color:var(--ink2);max-height:130px;overflow-y:auto}
pre.box.think{background:var(--blue-wash);color:#1e3a8a;border-color:#bfd4fe;font-family:system-ui,-apple-system,sans-serif;font-size:13.2px;line-height:1.68}
pre.box.act{background:var(--green-wash);color:#065f46;border-color:#a7f3d0}
details.drawer{margin-top:12px;border:1px solid var(--ring);border-radius:10px;background:#fbfcfe;padding:10px 14px}
details.drawer summary{
  cursor:pointer;list-style:none;display:flex;justify-content:space-between;align-items:center;gap:10px;
  font-weight:650;font-size:13px;color:var(--ink);
}
details.drawer summary::-webkit-details-marker{display:none}
details.drawer .drawer-hint{font-size:12px;font-weight:500;color:var(--muted)}
details.drawer pre{margin-top:10px;max-height:300px;overflow:auto}
#lightbox{position:fixed;inset:0;background:rgba(15,23,42,.82);display:none;place-items:center;z-index:100;padding:24px;cursor:zoom-out}
#lightbox.open{display:grid}
#lightbox img{max-width:94vw;max-height:90vh;border-radius:10px;box-shadow:0 20px 50px rgba(0,0,0,.45);background:#000}
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div>
      <h1 id="docTitle"></h1>
      <div class="sub" id="docSub"></div>
    </div>
    <div class="badges" id="hdrBadges"></div>
  </div>
</header>
<main>
  <div class="stats" id="statsGrid"></div>
  <div class="layout">
    <aside class="elist" id="epList" aria-label="轨迹列表"></aside>
    <section class="viewer">
      <div class="vhead">
        <div class="badges" id="epBadges"></div>
        <div class="ctrls">
          <button class="btn" id="prevBtn">◀ 上一轮</button>
          <button class="btn pri" id="playBtn">▶ 播放</button>
          <button class="btn" id="nextBtn">下一轮 ▶</button>
        </div>
      </div>
      <div class="strip" id="stripBox" aria-label="对话轮次时间轴"></div>
      <div class="io-grid">
        <div class="panel">
          <div class="panel-head">
            <span class="role-pill">USER · 模型输入 (Observation &amp; Context)</span>
            <span class="badge" id="camCountBadge"></span>
          </div>
          <div class="panel-body" id="userPanel"></div>
        </div>
        <div class="panel">
          <div class="panel-head asst">
            <span class="role-pill">ASSISTANT · 监督输出 (Reasoning &amp; Action)</span>
            <span class="badge" id="supBadge"></span>
          </div>
          <div class="panel-body" id="asstPanel"></div>
        </div>
      </div>
      <details class="drawer">
        <summary><span>物理观测与动作契约（contract.json）</span><span class="drawer-hint">展开 / 收起 ▾</span></summary>
        <pre class="box" id="contractBox"></pre>
      </details>
      <details class="drawer">
        <summary><span>当前轮次原始消息 (JSON)</span><span class="drawer-hint">展开 / 收起 ▾</span></summary>
        <pre class="box" id="rawMsgBox"></pre>
      </details>
    </section>
  </div>
</main>
<div id="lightbox" onclick="this.classList.remove('open')"><img id="lightboxImg" alt="Zoomed camera frame"></div>
<div id="epUidPop" role="tooltip" onmouseenter="cancelUidPopHide()" onmouseleave="scheduleUidPopHide()"></div>
<script>
const PAYLOAD = __PAYLOAD_JSON__;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
let epIdx = 0, turnIdx = 0, timer = null, uidPopTimer = null;

function showUidPop(el, idx){
  if(!el || el.scrollWidth <= el.clientWidth + 1) return;
  cancelUidPopHide();
  const ep = PAYLOAD.episodes[idx];
  if(!ep) return;
  const pop = $('epUidPop');
  pop.textContent = ep.uid;
  pop.classList.add('open');
  const r = el.getBoundingClientRect();
  const pw = pop.offsetWidth || 320;
  const ph = pop.offsetHeight || 30;
  const left = Math.max(12, Math.min(r.left, window.innerWidth - pw - 12));
  const top = Math.max(12, Math.min(r.top - 5, window.innerHeight - ph - 12));
  pop.style.left = left + 'px';
  pop.style.top = top + 'px';
}

function cancelUidPopHide(){
  if(uidPopTimer !== null){ clearTimeout(uidPopTimer); uidPopTimer = null; }
}

function scheduleUidPopHide(){
  cancelUidPopHide();
  uidPopTimer = setTimeout(() => {
    const sel = window.getSelection ? window.getSelection() : null;
    const pop = $('epUidPop');
    if(sel && !sel.isCollapsed && pop && pop.contains(sel.anchorNode)) return;
    pop.classList.remove('open');
  }, 160);
}

window.addEventListener('scroll', () => { $('epUidPop').classList.remove('open'); }, true);

function zoomImg(src){
  $('lightboxImg').src = src;
  $('lightbox').classList.add('open');
}

(function(){
  let embedded = false;
  try { embedded = new URLSearchParams(window.location.search).get('embed') === '1' || window.self !== window.top; }
  catch(_) { embedded = true; }
  if(embedded) document.body.classList.add('embedded');
})();

function initHeader(){
  const m = PAYLOAD.meta;
  $('docTitle').textContent = m.title;
  $('docSub').textContent = `Benchmark: ${m.benchmark_id} · Embodiment: ${m.embodiment}`;
  const valCls = m.validation_status === 'PASS' ? 'ok' : (m.validation_status === 'FAIL' ? 'bad' : 'warn');
  const splitCls = m.dataset_split === 'eval' ? 'warn' : (m.dataset_split === 'train' ? 'ok' : 'blue');
  const tierBadge = m.outcome_tier === 'success_complete'
    ? '<span class="badge ok">✅ success_complete</span>'
    : m.outcome_tier === 'goal_directed_partial'
      ? '<span class="badge warn">🎯 goal_directed_partial</span>'
      : m.outcome_tier === 'split_by_episode_meta'
        ? '<span class="badge blue">🔀 outcome_tier: per-episode</span>'
        : '';
  $('hdrBadges').innerHTML = [
    `<span class="badge ${valCls}">Validation: ${esc(m.validation_status)}</span>`,
    `<span class="badge ${splitCls}">Split: ${esc(m.dataset_split || (m.training_eligible ? 'train' : 'eval'))}</span>`,
    tierBadge,
    m.rollout_method ? `<span class="badge">Method: ${esc(m.rollout_method)}</span>` : '',
    m.cot_pattern ? `<span class="badge">CoT: ${esc(m.cot_pattern)}</span>` : `<span class="badge">CoT: ${esc(m.cot_source)}</span>`,
    m.hf_dataset_id ? `<a class="badge" style="text-decoration:none" href="https://huggingface.co/datasets/${esc(m.hf_dataset_id)}" target="_blank" rel="noopener">🤗 ${esc(m.hf_dataset_id)}</a>` : ''
  ].join('');

  const s = PAYLOAD.stats;
  const dofStr = m.action_dim > 0 ? `${m.action_dim} DoF · ` : '';
  const tiles = [
    [`${PAYLOAD.episodes.length} / ${s.total_episodes}`, `抽样 / 总轨迹${s.unique_layouts ? ` (${s.unique_layouts} layouts)` : ''}`],
    [s.total_supervised_turns.toLocaleString(), '总监督轮次'],
    [`${s.cameras_declared} 路`, `声明相机 (${(m.cameras || []).join(', ') || '-'})`],
    [m.control_mode || '-', `动作空间 (${dofStr}${m.action_frame || 'base'})`],
    [s.avg_rationale_words ? `${s.avg_rationale_words} words` : 'None', '平均 <think> 词数']
  ];
  $('statsGrid').innerHTML = tiles.map(([v,k]) => `<div class="tile"><div class="v">${esc(v)}</div><div class="k">${esc(k)}</div></div>`).join('');
  $('contractBox').textContent = JSON.stringify(PAYLOAD.contract, null, 2);
}

function renderEpList(){
  $('epList').innerHTML = PAYLOAD.episodes.map((ep, i) => {
    const em = ep.meta || {};
    const layoutTag = em.layout_id || em.initial_state_id || em.scene_id || em.seed || '';
    const bits = [];
    if(em.outcome_tier) bits.push(em.outcome_tier === 'success_complete' ? '✅ complete' : '🎯 partial');
    else bits.push(em.success === true ? '✓ success' : (em.success === false ? 'partial/unsolved' : 'rollout'));
    if(em.split) bits.push(`split:${em.split}`);
    if(layoutTag) bits.push(`layout:${layoutTag}`);
    return `
    <button class="ecard ${i===epIdx?'on':''}" onclick="selectEp(${i})">
      <div class="top"><span class="ep-uid" onmouseenter="showUidPop(this,${i})" onmouseleave="scheduleUidPopHide()">#${i+1} · ${esc(ep.uid)}</span><span class="ep-turns">${ep.supervised_turns}/${ep.num_turns} turns</span></div>
      <span class="title">${esc(ep.task)}</span>
      <div class="meta">${esc(bits.join(' · '))}</div>
    </button>`;
  }).join('');
}

function stopPlay(){
  if(timer !== null){ clearInterval(timer); timer = null; }
  $('playBtn').textContent = '▶ 播放';
}

function togglePlay(){
  if(timer !== null){ stopPlay(); return; }
  const ep = PAYLOAD.episodes[epIdx];
  if(!ep || !ep.turns.length) return;
  if(turnIdx >= ep.turns.length - 1) selectTurn(0);
  $('playBtn').textContent = '❚❚ 暂停';
  timer = setInterval(() => {
    const cur = PAYLOAD.episodes[epIdx];
    if(turnIdx >= cur.turns.length - 1){ stopPlay(); return; }
    selectTurn(turnIdx + 1);
  }, 1800);
}

function selectEp(i){
  stopPlay();
  epIdx = Math.max(0, Math.min(PAYLOAD.episodes.length - 1, i));
  turnIdx = 0;
  renderEpList();
  const ep = PAYLOAD.episodes[epIdx];
  $('stripBox').innerHTML = ep.turns.map((t, j) =>
    `<button class="${t.supervised?'sup':''}" onclick="stopPlay();selectTurn(${j})" title="Turn #${t.turn_number} (${t.supervised?'Supervised':'Context only'})">${t.turn_number}</button>`
  ).join('');
  selectTurn(0);
}

function selectTurn(k){
  const ep = PAYLOAD.episodes[epIdx];
  if(!ep || !ep.turns.length) return;
  turnIdx = Math.max(0, Math.min(ep.turns.length - 1, k));
  const t = ep.turns[turnIdx];
  const totalT = ep.total_turns || ep.num_turns || ep.turns.length;
  const sampledNote = ep.turns.length < totalT ? ` · 抽样 ${ep.turns.length} 轮` : '';

  const em = ep.meta || {};
  const layoutTag = em.layout_id || em.initial_state_id || em.scene_id || em.seed || '';
  $('epBadges').innerHTML = [
    `<span class="badge blue uid-chip" title="${esc(ep.uid)}">${esc(ep.uid)}</span>`,
    `<span class="badge">轮次 #${t.turn_number} / ${totalT}${sampledNote} (msg #${t.assistant_msg_index})</span>`,
    layoutTag ? `<span class="badge">layout: ${esc(layoutTag)}</span>` : '',
    em.split ? `<span class="badge ${em.split === 'eval' ? 'warn' : 'ok'}">split: ${esc(em.split)}</span>` : '',
    em.outcome_tier ? `<span class="badge ${em.outcome_tier === 'success_complete' ? 'ok' : 'warn'}">${esc(em.outcome_tier)}</span>` : '',
    em.success_evidence ? `<span class="badge ok">${esc(em.success_evidence)}</span>` : ''
  ].join('');

  $('prevBtn').disabled = turnIdx === 0;
  $('nextBtn').disabled = turnIdx === ep.turns.length - 1;
  [...$('stripBox').children].forEach((b, j) => b.classList.toggle('on', j === turnIdx));

  const nCams = t.images.length;
  $('camCountBadge').textContent = `${nCams} 张同步观测图`;
  const camGridCls = nCams <= 1 ? 'cams single' : (nCams % 2 === 1 ? 'cams odd' : 'cams');
  const camsHtml = nCams
    ? `<div class="lbl">同步相机观测（点击图片放大）</div><div class="${camGridCls}">${t.images.map(im =>
        `<figure><img src="${im.data}" alt="${esc(im.camera)}" onclick="zoomImg(this.src)"><figcaption title="${esc(im.path)}">${esc(im.camera)}</figcaption></figure>`
      ).join('')}</div>`
    : `<div class="lbl">同步相机观测</div><pre class="box">(本轮无新增图片)</pre>`;

  const sysHtml = ep.system
    ? `<div class="lbl">System Prompt / 任务与动作协议</div><pre class="box sys">${esc(ep.system)}</pre>`
    : '';

  $('userPanel').innerHTML = `${sysHtml}${camsHtml}<div class="lbl">User 状态与环境反馈文本</div><pre class="box">${esc(t.user_text)}</pre>`;

  $('supBadge').className = 'badge ' + (t.supervised ? 'ok' : 'warn');
  $('supBadge').textContent = t.supervised ? 'SUPERVISED (loss_mask = 1)' : 'CONTEXT ONLY (loss_mask = 0)';

  const cotHtml = t.rationale !== null
    ? `<div class="lbl">&lt;think&gt; 动作依据 (${t.rationale_words} words)</div><pre class="box think">${esc(t.rationale)}</pre>`
    : `<div class="lbl">&lt;think&gt; 动作依据</div><pre class="box" style="color:var(--muted)">(无 &lt;think&gt; 文本)</pre>`;

  $('asstPanel').innerHTML = `${cotHtml}<div class="lbl">输出动作 (Action)</div><pre class="box act">${esc(t.action)}</pre>`;
  $('rawMsgBox').textContent = JSON.stringify(t.raw_messages, null, 2);
}

$('playBtn').onclick = togglePlay;
$('prevBtn').onclick = () => { stopPlay(); selectTurn(turnIdx - 1); };
$('nextBtn').onclick = () => { stopPlay(); selectTurn(turnIdx + 1); };
document.addEventListener('keydown', e => {
  if(e.altKey || e.ctrlKey || e.metaKey) return;
  if(e.key === 'Escape'){
    if($('lightbox').classList.contains('open')) $('lightbox').classList.remove('open');
    else if(window.self !== window.top){ try{ window.parent.postMessage({type:'sharerua-close-modal'}, '*'); }catch(_){} }
  }
  if(e.key === 'ArrowLeft'){ e.preventDefault(); stopPlay(); selectTurn(turnIdx - 1); }
  if(e.key === 'ArrowRight'){ e.preventDefault(); stopPlay(); selectTurn(turnIdx + 1); }
});

initHeader();
if(PAYLOAD.episodes.length) selectEp(0);
</script>
</body>
</html>
"""


def build_review_html(
    dataset_dir: Path,
    output_path: Path | None = None,
    max_episodes: int = 5,
    max_turns: int = DEFAULT_MAX_REVIEW_TURNS,
    seed: int | None = None,
) -> Path:
    """Build an offline trajectory preview for up to max_episodes randomly sampled rollouts (streaming, O(max_episodes) RAM)."""
    dataset_dir = resolve_dataset_dir(dataset_dir)
    rollouts_path = dataset_dir / "rollouts.jsonl"
    contract_path = dataset_dir / "contract.json"
    submission_path = dataset_dir / "submission.json"
    report_path = dataset_dir / "validation_report.json"

    contract = json.loads(contract_path.read_text(encoding="utf-8")) if contract_path.exists() else {}
    submission = json.loads(submission_path.read_text(encoding="utf-8")) if submission_path.exists() else {}
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    camera_names = [str(c.get("id", f"cam_{i}")) for i, c in enumerate(contract.get("cameras", []))]

    if rollouts_path.exists():
        selected_rows, total_episode_count = _stream_select_review_episodes(rollouts_path, max_episodes, seed=seed)
        if not selected_rows:
            raise ValueError(f"No episodes found in {rollouts_path}")
        episodes = [
            extract_episode_payload(r, dataset_dir, camera_names, max_turns=max_turns)
            for r in selected_rows
        ]
    else:
        selected_pq, total_episode_count = _stream_select_parquet_review_episodes(dataset_dir, max_episodes, seed=seed)
        if not selected_pq:
            raise ValueError(f"No episodes found in {rollouts_path} or {dataset_dir / 'data'}")
        episodes = [
            extract_episode_payload(r, dataset_dir, camera_names, max_turns=max_turns, embedded_images=imgs)
            for r, imgs in selected_pq
        ]
    rep_stats = report.get("stats", {})

    title = submission.get("title") or dataset_dir.name
    action_spec = contract.get("action_spec", {})
    dmeta = submission.get("dataset_meta") if isinstance(submission.get("dataset_meta"), dict) else {}
    training_eligible = bool(submission.get("training_eligible", True))
    dataset_split = str(
        submission.get("dataset_split")
        or ("example" if submission.get("is_example") else ("train" if training_eligible else "eval"))
    )
    payload = {
        "meta": {
            "title": title,
            "slug": submission.get("slug", dataset_dir.name),
            "benchmark_id": submission.get("benchmark_id", "custom"),
            "source_track": submission.get("source_track", "unspecified"),
            "cot_source": submission.get("cot_source", "unspecified"),
            "dataset_split": dataset_split,
            "training_eligible": training_eligible,
            "rollout_method": str(dmeta.get("rollout_method") or ""),
            "cot_pattern": str(dmeta.get("cot_pattern") or ""),
            "outcome_tier": str(dmeta.get("outcome_tier") or ""),
            "hf_dataset_id": submission.get("hf_dataset_id", ""),
            "embodiment": contract.get("embodiment", "unknown"),
            "cameras": camera_names,
            "control_mode": action_spec.get("control_mode", ""),
            "action_dim": compute_action_dim(contract),
            "action_frame": action_spec.get("coordinate_frame", ""),
            "validation_status": report.get("status", "UNVALIDATED"),
        },
        "stats": {
            "total_episodes": rep_stats.get("episodes", total_episode_count),
            "total_supervised_turns": rep_stats.get(
                "supervised_turns", sum(ep["supervised_turns"] for ep in episodes)
            ),
            "unique_layouts": rep_stats.get("unique_layouts", 0),
            "cameras_declared": len(camera_names),
            "avg_rationale_words": rep_stats.get("avg_rationale_words", 0.0),
        },
        "contract": contract,
        "episodes": episodes,
    }

    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = REVIEW_HTML_TEMPLATE.replace("__PAGE_TITLE__", title).replace("__PAYLOAD_JSON__", safe_json)

    filename = hf_preview_filename(str(submission.get("hf_dataset_id", "")))
    target = output_path.resolve() if output_path else dataset_dir / (filename or f"{dataset_dir.name}.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_review.py",
        description="Build a standalone offline trajectory preview HTML for visual inspection.",
    )
    parser.add_argument("dataset_dir", type=Path, help="Dataset directory containing rollouts.jsonl and contract.json")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output HTML path (defaults to <dataset-name>.html inside the dataset directory)",
    )
    parser.add_argument("--max-episodes", type=int, default=5, help="Maximum sampled episodes to embed (default: 5)")
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_REVIEW_TURNS,
        help=f"Maximum evenly sampled turns per episode in the preview (default: {DEFAULT_MAX_REVIEW_TURNS}; 0 = all turns)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for episode sampling (default: random)")
    args = parser.parse_args(argv)
    out = build_review_html(
        args.dataset_dir,
        output_path=args.output,
        max_episodes=args.max_episodes,
        max_turns=args.max_turns,
        seed=args.seed,
    )
    print(f"Built offline trajectory preview: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
