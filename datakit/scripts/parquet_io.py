"""Hugging Face native Parquet shard packing, unpacking, and streaming reader for ShareRUA."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SHARD_MB = 256
DEFAULT_ROW_GROUP_MB = 32
PARQUET_SCHEMA_VERSION = "sharerua.parquet.v2"
# File names written by pack_dataset_to_parquet(); nothing else under data/ is ever deleted.
_PACKED_SHARD_RE = re.compile(r"(?:train|eval)-\d{5}-of-\d{5}\.parquet")
_TMP_SHARD_RE = re.compile(r"\.tmp_(?:train|eval)_\d{5}\.parquet")


def pyarrow_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        import pyarrow.parquet  # noqa: F401
        return True
    except ImportError:
        return False


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        return pa, pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for ShareRUA Parquet packing/reading. Install it with: pip install pyarrow"
        ) from exc


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_preview_thumbnail(img_bytes: bytes, rel_path: str, max_side: int = 384, quality: int = 82) -> dict[str, Any]:
    """Create a lightweight JPEG thumbnail for Hugging Face Dataset Viewer (falls back to raw bytes without Pillow)."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(img_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            thumb_name = f"preview/{Path(rel_path).parent.name}_{Path(rel_path).stem}.jpg"
            return {"bytes": buf.getvalue(), "path": thumb_name}
    except Exception:
        return {"bytes": img_bytes, "path": rel_path}


def build_arrow_schema():
    """Return the canonical ShareRUA Arrow schema with Hugging Face Dataset Viewer Image metadata."""
    pa, _ = _require_pyarrow()

    content_block_type = pa.struct(
        [
            ("type", pa.string()),
            ("text", pa.string()),
            ("image_index", pa.int32()),
        ]
    )
    message_type = pa.struct(
        [
            ("role", pa.string()),
            ("content", pa.list_(content_block_type)),
            ("reasoning_content", pa.string()),
            ("tool_calls_json", pa.string()),
            ("tool_call_id", pa.string()),
            ("name", pa.string()),
        ]
    )
    image_type = pa.struct(
        [
            ("bytes", pa.binary()),
            ("path", pa.string()),
        ]
    )

    hf_metadata = {
        "info": {
            "features": {
                "uid": {"dtype": "string", "_type": "Value"},
                "preview_image": {"_type": "Image"},
                "split": {"dtype": "string", "_type": "Value"},
                "benchmark": {"dtype": "string", "_type": "Value"},
                "suite_or_task": {"dtype": "string", "_type": "Value"},
                "layout_id": {"dtype": "string", "_type": "Value"},
                "num_turns": {"dtype": "int32", "_type": "Value"},
                "num_images": {"dtype": "int32", "_type": "Value"},
                "success": {"dtype": "bool", "_type": "Value"},
                "outcome_tier": {"dtype": "string", "_type": "Value"},
                "tools_json": {"dtype": "string", "_type": "Value"},
                "messages": [
                    {
                        "role": {"dtype": "string", "_type": "Value"},
                        "content": [
                            {
                                "type": {"dtype": "string", "_type": "Value"},
                                "text": {"dtype": "string", "_type": "Value"},
                                "image_index": {"dtype": "int32", "_type": "Value"},
                            }
                        ],
                        "reasoning_content": {"dtype": "string", "_type": "Value"},
                        "tool_calls_json": {"dtype": "string", "_type": "Value"},
                        "tool_call_id": {"dtype": "string", "_type": "Value"},
                        "name": {"dtype": "string", "_type": "Value"},
                    }
                ],
                "images": {"feature": {"_type": "Image"}, "_type": "Sequence"},
                "supervise": {"feature": {"dtype": "int32", "_type": "Value"}, "_type": "Sequence"},
                "meta_json": {"dtype": "string", "_type": "Value"},
            }
        }
    }

    fields = [
        pa.field("uid", pa.string()),
        pa.field("preview_image", image_type),
        pa.field("split", pa.string()),
        pa.field("benchmark", pa.string()),
        pa.field("suite_or_task", pa.string()),
        pa.field("layout_id", pa.string()),
        pa.field("num_turns", pa.int32()),
        pa.field("num_images", pa.int32()),
        pa.field("success", pa.bool_()),
        pa.field("outcome_tier", pa.string()),
        pa.field("tools_json", pa.string()),
        pa.field("messages", pa.list_(message_type)),
        pa.field("images", pa.list_(image_type)),
        pa.field("supervise", pa.list_(pa.int32())),
        pa.field("meta_json", pa.string()),
    ]
    return pa.schema(
        fields,
        metadata={
            b"huggingface": json.dumps(hf_metadata, ensure_ascii=False).encode("utf-8"),
            b"sharerua_schema_version": PARQUET_SCHEMA_VERSION.encode("utf-8"),
        },
    )


def _extract_layout_id(meta: dict[str, Any]) -> str:
    for key in ("layout_id", "initial_state_id", "scene_id", "instance_id", "seed"):
        val = meta.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _resolve_episode_split(meta: dict[str, Any], submission: dict[str, Any]) -> str:
    ep_split = str(meta.get("split") or "").strip().lower()
    if ep_split in {"train", "eval"}:
        return ep_split
    ds_split = str(submission.get("dataset_split") or "").strip().lower()
    if ds_split == "eval":
        return "eval"
    if ds_split == "train":
        return "train"
    if submission.get("training_eligible") is False and not submission.get("is_example", False):
        return "eval"
    return "train"


def encode_episode_row(
    row: dict[str, Any],
    staging_dir: Path,
    submission: dict[str, Any],
) -> tuple[dict[str, Any], str, int, int]:
    """Convert one rollouts.jsonl episode dict into a typed Parquet row.

    Returns (parquet_row, split_name, estimated_raw_bytes, num_images).
    """
    uid = str(row["uid"])
    raw_messages = row["messages"]
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}

    images: list[dict[str, Any]] = []
    typed_messages: list[dict[str, Any]] = []
    raw_bytes_total = len(uid.encode("utf-8"))
    assistant_indices: list[int] = []

    raw_tools = row.get("tools")
    tools_json = (
        json.dumps(raw_tools, ensure_ascii=False)
        if isinstance(raw_tools, list) and raw_tools
        else None
    )
    if tools_json is not None:
        raw_bytes_total += len(tools_json.encode("utf-8"))

    for msg_idx, msg in enumerate(raw_messages):
        role = str(msg["role"])
        if role == "assistant":
            assistant_indices.append(msg_idx)
        content = msg.get("content")
        blocks: list[dict[str, Any]] = []
        if content is None:
            pass
        elif isinstance(content, str):
            if content or not msg.get("tool_calls"):
                blocks.append({"type": "text", "text": content, "image_index": None})
                raw_bytes_total += len(content.encode("utf-8"))
        elif isinstance(content, list):
            for blk in content:
                btype = str(blk["type"])
                if btype == "text":
                    txt = str(blk.get("text", ""))
                    blocks.append({"type": "text", "text": txt, "image_index": None})
                    raw_bytes_total += len(txt.encode("utf-8"))
                elif btype == "image":
                    rel = str(blk["image"])
                    rel_path = Path(rel)
                    if rel_path.is_absolute() or ".." in rel_path.parts:
                        raise ValueError(f"Unsafe image path in episode {uid}: {rel!r}")
                    full_path = staging_dir / rel_path
                    img_bytes = full_path.read_bytes()
                    img_idx = len(images)
                    images.append({"bytes": img_bytes, "path": rel})
                    blocks.append({"type": "image", "text": None, "image_index": img_idx})
                    raw_bytes_total += len(img_bytes) + len(rel.encode("utf-8"))
                else:
                    raise ValueError(f"Unsupported content block type {btype!r} in episode {uid}")
        else:
            raise ValueError(f"Unsupported message content type in episode {uid} msg {msg_idx}")

        reasoning_val = msg.get("reasoning_content")
        reasoning_str = str(reasoning_val) if isinstance(reasoning_val, str) else None
        if reasoning_str:
            raw_bytes_total += len(reasoning_str.encode("utf-8"))

        raw_tc = msg.get("tool_calls")
        tool_calls_json = (
            json.dumps(raw_tc, ensure_ascii=False)
            if isinstance(raw_tc, list) and raw_tc
            else None
        )
        if tool_calls_json:
            raw_bytes_total += len(tool_calls_json.encode("utf-8"))

        tc_id_val = msg.get("tool_call_id")
        tc_id_str = str(tc_id_val) if tc_id_val is not None else None
        name_val = msg.get("name")
        name_str = str(name_val) if name_val is not None else None

        typed_messages.append(
            {
                "role": role,
                "content": blocks,
                "reasoning_content": reasoning_str,
                "tool_calls_json": tool_calls_json,
                "tool_call_id": tc_id_str,
                "name": name_str,
            }
        )

    supervise = row.get("supervise")
    if supervise is None:
        supervise_list = [int(i) for i in assistant_indices]
    else:
        supervise_list = [int(i) for i in supervise]

    split = _resolve_episode_split(meta, submission)
    benchmark = str(meta.get("benchmark") or submission.get("benchmark_id") or "")
    suite_or_task = str(meta.get("suite_or_task") or meta.get("task") or "")
    layout_id = _extract_layout_id(meta)
    success_val = meta.get("success") if isinstance(meta.get("success"), bool) else None
    outcome_tier = str(meta.get("outcome_tier") or "")
    meta_json = json.dumps(meta, ensure_ascii=False)
    raw_bytes_total += len(meta_json.encode("utf-8"))

    preview_image = (
        _make_preview_thumbnail(images[0]["bytes"], images[0]["path"])
        if images
        else None
    )
    if preview_image is not None:
        raw_bytes_total += len(preview_image["bytes"])

    parquet_row = {
        "uid": uid,
        "preview_image": preview_image,
        "split": split,
        "benchmark": benchmark,
        "suite_or_task": suite_or_task,
        "layout_id": layout_id,
        "num_turns": len(assistant_indices),
        "num_images": len(images),
        "success": success_val,
        "outcome_tier": outcome_tier,
        "tools_json": tools_json,
        "messages": typed_messages,
        "images": images,
        "supervise": supervise_list,
        "meta_json": meta_json,
    }
    return parquet_row, split, raw_bytes_total, len(images)


def decode_parquet_row(
    row: dict[str, Any],
    *,
    write_images_root: Path | None = None,
) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
    """Reconstruct a rollouts.jsonl episode dict and (rel_path, image_bytes) pairs from a Parquet row."""
    uid = str(row["uid"])
    images = row.get("images") or []
    image_pairs: list[tuple[str, bytes]] = []
    for idx, img_entry in enumerate(images):
        rel = str((img_entry or {}).get("path") or f"frames/{uid}/img_{idx:04d}.jpg")
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValueError(f"Unsafe image path in parquet episode {uid}: {rel!r}")
        img_bytes = (img_entry or {}).get("bytes")
        if img_bytes is None:
            raise ValueError(f"Missing image bytes in parquet episode {uid} image[{idx}]")
        image_pairs.append((rel, bytes(img_bytes)))
        if write_images_root is not None:
            dest = write_images_root / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(bytes(img_bytes))

    messages: list[dict[str, Any]] = []
    for msg in row.get("messages") or []:
        role = str(msg["role"])
        raw_blocks = msg.get("content") or []
        has_image = any(str(b.get("type")) == "image" for b in raw_blocks)
        if not raw_blocks:
            content_out: Any = ""
        elif not has_image and len(raw_blocks) == 1 and str(raw_blocks[0].get("type")) == "text":
            content_out = str(raw_blocks[0].get("text") or "")
        else:
            out_blocks: list[dict[str, Any]] = []
            for blk in raw_blocks:
                btype = str(blk.get("type"))
                if btype == "text":
                    out_blocks.append({"type": "text", "text": str(blk.get("text") or "")})
                elif btype == "image":
                    idx = int(blk["image_index"])
                    if idx < 0 or idx >= len(image_pairs):
                        raise ValueError(f"Invalid image_index {idx} in parquet episode {uid}")
                    out_blocks.append({"type": "image", "image": image_pairs[idx][0]})
                else:
                    raise ValueError(f"Unsupported block type {btype!r} in parquet episode {uid}")
            content_out = out_blocks

        out_msg: dict[str, Any] = {"role": role, "content": content_out}
        if isinstance(msg.get("reasoning_content"), str):
            out_msg["reasoning_content"] = msg["reasoning_content"]
        tc_raw = msg.get("tool_calls_json")
        if isinstance(tc_raw, str) and tc_raw.strip():
            out_msg["tool_calls"] = json.loads(tc_raw)
        if isinstance(msg.get("tool_call_id"), str) and msg["tool_call_id"]:
            out_msg["tool_call_id"] = msg["tool_call_id"]
        if isinstance(msg.get("name"), str) and msg["name"]:
            out_msg["name"] = msg["name"]
        messages.append(out_msg)

    meta_raw = row.get("meta_json")
    meta = json.loads(meta_raw) if isinstance(meta_raw, str) and meta_raw.strip() else {}
    out_row: dict[str, Any] = {
        "uid": uid,
    }
    tools_raw = row.get("tools_json")
    if isinstance(tools_raw, str) and tools_raw.strip():
        out_row["tools"] = json.loads(tools_raw)
    out_row["messages"] = messages
    supervise = row.get("supervise")
    if supervise is not None:
        out_row["supervise"] = [int(i) for i in supervise]
    if meta:
        out_row["meta"] = meta
    return out_row, image_pairs


def find_parquet_shards(dataset_dir: Path) -> list[Path]:
    """Return sorted Parquet shards under data/ (recursively) or multi-config subdirectories."""
    def _shard_sort_key(p: Path) -> tuple[int, str]:
        split = p.stem.split("-")[0] if "-" in p.stem else p.stem
        rank = 0 if split == "train" else (1 if split == "eval" else 2)
        try:
            rel = p.relative_to(dataset_dir).as_posix()
        except ValueError:
            rel = p.name
        return (rank, rel)

    data_dir = dataset_dir / "data"
    if data_dir.is_dir():
        in_data = [
            p for p in data_dir.rglob("*.parquet")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(dataset_dir).parts)
        ]
        if in_data:
            return sorted(in_data, key=_shard_sort_key)

    skip_roots = {"staging", "hf_dataset", "hf_parquet", "__pycache__"}
    nested = [
        p for p in dataset_dir.rglob("*.parquet")
        if p.is_file()
        and not any(part.startswith(".") for part in p.relative_to(dataset_dir).parts)
        and (len(p.relative_to(dataset_dir).parts) == 1 or p.relative_to(dataset_dir).parts[0] not in skip_roots)
    ]
    return sorted(nested, key=_shard_sort_key)


def iter_parquet_episodes(dataset_dir: Path) -> Iterator[tuple[int, dict[str, Any], list[tuple[str, bytes]]]]:
    """Stream (1-based episode_no, rollouts_row, [(rel_path, img_bytes), ...]) across data/*.parquet."""
    _, pq = _require_pyarrow()
    shards = find_parquet_shards(dataset_dir)
    if not shards:
        return
    ep_no = 0
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=32):
            for rec in batch.to_pylist():
                ep_no += 1
                row, img_pairs = decode_parquet_row(rec, write_images_root=None)
                yield ep_no, row, img_pairs


def read_output_slug(out_dir: Path) -> str | None:
    """Return the dataset slug recorded in out_dir/submission.json, if there is one."""
    try:
        submission = json.loads((out_dir / "submission.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    slug = submission.get("slug") if isinstance(submission, dict) else None
    return slug if isinstance(slug, str) and slug else None


def _clear_previous_shards(out_dir: Path, slug: str | None) -> None:
    """Delete shards left by an earlier pack of the same dataset; refuse if data/ holds anything else."""
    data_dir = out_dir / "data"
    if not data_dir.exists():
        return
    entries = [p for p in sorted(data_dir.iterdir()) if p.name != ".DS_Store"] if data_dir.is_dir() else [data_dir]
    tmp_shards = [p for p in entries if p.is_file() and _TMP_SHARD_RE.fullmatch(p.name)]
    old_shards = [p for p in entries if p.is_file() and _PACKED_SHARD_RE.fullmatch(p.name)]
    foreign = [p for p in entries if p not in tmp_shards and p not in old_shards]
    if old_shards and (not slug or read_output_slug(out_dir) != slug):
        foreign = old_shards + foreign
    if foreign:
        names = ", ".join(p.name for p in foreign[:5]) + (", ..." if len(foreign) > 5 else "")
        raise FileExistsError(
            f"Refusing to overwrite {data_dir}: it contains files that are not from an earlier pack of "
            f"{slug or 'this dataset'} ({names}). Nothing was deleted; choose another output directory or move them first."
        )
    for path in tmp_shards + old_shards:
        path.unlink()


def pack_dataset_to_parquet(
    staging_dir: Path,
    out_dir: Path,
    *,
    shard_mb: int = DEFAULT_SHARD_MB,
    row_group_mb: int = DEFAULT_ROW_GROUP_MB,
    submission: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Pack staging_dir/(rollouts.jsonl + frames/) into out_dir/data/<split>-00000-of-000XX.parquet shards.

    Streams bounded Parquet row groups (~row_group_mb MiB each) into ~shard_mb MiB files so peak RAM stays low
    and Hugging Face Dataset Viewer / streaming readers open individual episodes quickly even for long-horizon
    trajectories (hundreds of turns per episode).

    Returns a manifest list with path, split, episodes, images, size_bytes, and sha256 per shard.
    """
    pa, pq = _require_pyarrow()
    staging_dir = staging_dir.resolve()
    out_dir = out_dir.resolve()
    rollouts_path = staging_dir / "rollouts.jsonl"
    if not rollouts_path.exists():
        raise FileNotFoundError(f"Missing {rollouts_path}")

    if submission is None:
        sub_path = staging_dir / "submission.json"
        submission = json.loads(sub_path.read_text(encoding="utf-8")) if sub_path.exists() else {}

    schema = build_arrow_schema()
    data_dir = out_dir / "data"
    _clear_previous_shards(out_dir, submission.get("slug"))
    data_dir.mkdir(parents=True, exist_ok=True)

    target_shard_bytes = max(1, int(shard_mb)) * 1024 * 1024
    target_rg_bytes = min(target_shard_bytes, max(1, int(row_group_mb)) * 1024 * 1024)

    # Per-split streaming state
    writers: dict[str, Any] = {}
    open_tmp_paths: dict[str, Path] = {}
    rg_rows: dict[str, list[dict[str, Any]]] = {}
    rg_bytes: dict[str, int] = {}
    shard_est_bytes: dict[str, int] = {}
    shard_episodes: dict[str, int] = {}
    shard_images: dict[str, int] = {}
    tmp_shards: dict[str, list[tuple[Path, int, int]]] = {}

    def _ensure_writer(split_name: str) -> Any:
        if split_name not in writers:
            idx = len(tmp_shards.get(split_name, []))
            tmp_path = data_dir / f".tmp_{split_name}_{idx:05d}.parquet"
            open_tmp_paths[split_name] = tmp_path
            writers[split_name] = pq.ParquetWriter(tmp_path, schema=schema, compression="zstd")
        return writers[split_name]

    def _flush_row_group(split_name: str) -> None:
        rows = rg_rows.get(split_name)
        if not rows:
            return
        writer = _ensure_writer(split_name)
        table = pa.Table.from_pylist(rows, schema=schema)
        writer.write_table(table)
        rg_rows[split_name] = []
        rg_bytes[split_name] = 0

    def _close_shard(split_name: str) -> None:
        _flush_row_group(split_name)
        writer = writers.pop(split_name, None)
        if writer is None:
            return
        writer.close()
        tmp_path = open_tmp_paths.pop(split_name)
        tmp_shards.setdefault(split_name, []).append(
            (tmp_path, shard_episodes.pop(split_name, 0), shard_images.pop(split_name, 0))
        )
        shard_est_bytes.pop(split_name, None)

    try:
        with rollouts_path.open("r", encoding="utf-8") as stream:
            for raw_line in stream:
                if not raw_line.strip():
                    continue
                ep = json.loads(raw_line)
                pq_row, split_name, est_bytes, num_imgs = encode_episode_row(ep, staging_dir, submission)

                cur_shard_bytes = shard_est_bytes.get(split_name, 0)
                has_shard_data = bool(rg_rows.get(split_name)) or (split_name in writers)
                if has_shard_data and (cur_shard_bytes + est_bytes > target_shard_bytes):
                    _close_shard(split_name)
                elif rg_rows.get(split_name) and (rg_bytes.get(split_name, 0) + est_bytes > target_rg_bytes):
                    _flush_row_group(split_name)

                rg_rows.setdefault(split_name, []).append(pq_row)
                rg_bytes[split_name] = rg_bytes.get(split_name, 0) + est_bytes
                shard_est_bytes[split_name] = shard_est_bytes.get(split_name, 0) + est_bytes
                shard_episodes[split_name] = shard_episodes.get(split_name, 0) + 1
                shard_images[split_name] = shard_images.get(split_name, 0) + num_imgs

        for split_name in list(set(writers.keys()) | set(rg_rows.keys())):
            _close_shard(split_name)
    except Exception:
        for writer in writers.values():
            try:
                writer.close()
            except Exception:
                pass
        raise

    manifest: list[dict[str, Any]] = []
    split_order = sorted(tmp_shards.keys(), key=lambda s: (0 if s == "train" else (1 if s == "eval" else 2), s))
    for split_name in split_order:
        items = tmp_shards[split_name]
        total = len(items)
        for idx, (tmp_path, ep_count, img_count) in enumerate(items):
            final_name = f"{split_name}-{idx:05d}-of-{total:05d}.parquet"
            final_path = data_dir / final_name
            tmp_path.rename(final_path)
            manifest.append(
                {
                    "path": f"data/{final_name}",
                    "split": split_name,
                    "episodes": ep_count,
                    "images": img_count,
                    "size_bytes": final_path.stat().st_size,
                    "sha256": _sha256_file(final_path),
                }
            )

    return manifest


def unpack_parquet_to_staging(parquet_dir: Path, out_dir: Path) -> dict[str, int]:
    """Unpack a ShareRUA Parquet HF dataset folder back into rollouts.jsonl + frames/."""
    _, pq = _require_pyarrow()
    parquet_dir = parquet_dir.resolve()
    out_dir = out_dir.resolve()
    shards = find_parquet_shards(parquet_dir)
    if not shards:
        raise FileNotFoundError(f"No data/*.parquet shards found under {parquet_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_written = 0
    images_written = 0
    rollouts_path = out_dir / "rollouts.jsonl"
    with rollouts_path.open("w", encoding="utf-8") as out_f:
        for shard in shards:
            pf = pq.ParquetFile(shard)
            for batch in pf.iter_batches(batch_size=32):
                for rec in batch.to_pylist():
                    ep_row, img_pairs = decode_parquet_row(rec, write_images_root=out_dir)
                    out_f.write(json.dumps(ep_row, ensure_ascii=False) + "\n")
                    episodes_written += 1
                    images_written += len(img_pairs)

    for fname in ("contract.json", "submission.json", "converter.py"):
        src = parquet_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    return {
        "shards": len(shards),
        "episodes": episodes_written,
        "images": images_written,
    }
