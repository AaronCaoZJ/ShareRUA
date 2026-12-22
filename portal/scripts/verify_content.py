"""Check a contribution's self-reported volume against the data files actually hosted on Hugging Face.

validation_report.json is written on the contributor's machine, so its counts prove nothing by themselves.
For Parquet datasets this reads only the footer of every declared shard (exact episode, supervised-turn and image
counts) and then downloads a few random row groups and runs the real validator on them. For JSONL datasets it streams
rollouts.jsonl, recomputing its SHA256 and counts. Anything that cannot be verified is an error, never a pass.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import io
import json
from pathlib import Path
import random
import struct
import sys
import tempfile
import time
from typing import Any
import urllib.error
from urllib.parse import quote
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datakit.scripts.validate import validate_dataset

FOOTER_GUESS_BYTES = 256 * 1024
MAX_FOOTER_BYTES = 64 * 1024 * 1024
MAX_SAMPLE_ROW_GROUP_BYTES = 128 * 1024 * 1024
MAX_JSONL_BYTES = 2 * 1024 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 256 * 1024 * 1024
SAMPLE_ROW_GROUPS = 2
FOOTER_WORKERS = 16
FETCH_ATTEMPTS = 4
RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}


class _SparseFile(io.RawIOBase):
    """Read-only view of a remote file for which only some byte ranges have been downloaded."""

    def __init__(self, size: int, chunks: list[tuple[int, bytes]]) -> None:
        super().__init__()
        self._size = size
        self._chunks = chunks
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer: Any) -> int:
        want = max(0, min(len(buffer), self._size - self._pos))
        done = 0
        while done < want:  # Arrow does not retry short reads, so fill the request across chunks.
            for start, data in self._chunks:
                if start <= self._pos < start + len(data):
                    piece = data[self._pos - start : self._pos - start + want - done]
                    buffer[done : done + len(piece)] = piece
                    self._pos += len(piece)
                    done += len(piece)
                    break
            else:
                raise OSError(f"byte {self._pos} was not downloaded")
        return done


def _open(url: str, hf_token: str | None, byte_range: str | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": "sharerua-audit/0.1"})
    if hf_token:
        # Unredirected: file downloads redirect to a signed CDN URL that must not receive the token.
        req.add_unredirected_header("Authorization", f"Bearer {hf_token}")
    if byte_range:
        req.add_header("Range", f"bytes={byte_range}")
    return urllib.request.urlopen(req, timeout=60)


def _retry(fn):
    for attempt in range(FETCH_ATTEMPTS):
        try:
            return fn()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP or attempt == FETCH_ATTEMPTS - 1:
                raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError):
            if attempt == FETCH_ATTEMPTS - 1:
                raise
        time.sleep(2**attempt)


def _fetch_range(url: str, hf_token: str | None, byte_range: str) -> tuple[int, int, bytes]:
    """Return (start offset, total file size, bytes) for an HTTP range request."""

    def once() -> tuple[int, int, bytes]:
        with _open(url, hf_token, byte_range) as resp:
            content_range = str(resp.headers.get("Content-Range") or "")
            if not content_range.startswith("bytes "):
                raise ValueError("server ignored the byte-range request")
            span, _, total = content_range[len("bytes ") :].partition("/")
            start, _, end = span.partition("-")
            data = resp.read()
            if len(data) != int(end) - int(start) + 1:
                raise ConnectionError("truncated byte-range response")
            return int(start), int(total), data

    return _retry(once)


def _read_shard_footer(url: str, hf_token: str | None) -> dict[str, Any]:
    import pyarrow.parquet as pq

    start, size, tail = _fetch_range(url, hf_token, f"-{FOOTER_GUESS_BYTES}")
    if len(tail) < 12 or tail[-4:] != b"PAR1":
        raise ValueError("not a Parquet file")
    footer_len = struct.unpack("<I", tail[-8:-4])[0] + 8
    if footer_len > min(size, MAX_FOOTER_BYTES):
        raise ValueError(f"implausible Parquet footer size ({footer_len} bytes)")
    if footer_len > len(tail):
        start, size, tail = _fetch_range(url, hf_token, f"-{footer_len}")
    meta = pq.read_metadata(_SparseFile(size, [(start, tail)]))

    supervised = images = 0
    has_supervise = has_images = False
    row_groups: list[dict[str, Any]] = []
    for g in range(meta.num_row_groups):
        rg = meta.row_group(g)
        spans: dict[str, tuple[int, int]] = {}
        recount = False
        for c in range(rg.num_columns):
            col = rg.column(c)
            path = col.path_in_schema
            begin = min(o for o in (col.dictionary_page_offset, col.data_page_offset) if o)
            spans[path] = (begin, begin + col.total_compressed_size)
            if path.split(".", 1)[0] == "supervise":
                has_supervise = True
                # A null or empty list still occupies one slot, so only a null-free column is an exact count.
                recount = col.statistics is None or not col.statistics.has_null_count or col.statistics.null_count > 0
                if not recount:
                    supervised += col.num_values
            elif path.split(".", 1)[0] == "images" and path.endswith(".path"):
                has_images = True
                images += col.num_values
        if recount:
            supervised += _count_supervised(url, size, (start, tail), g, spans, hf_token)
        row_groups.append(
            {
                "index": g,
                "rows": rg.num_rows,
                "start": min(s for s, _ in spans.values()),
                "end": max(e for _, e in spans.values()),
            }
        )
    if meta.num_rows and not has_supervise:
        raise ValueError("Parquet shard has no 'supervise' column")
    return {
        "rows": meta.num_rows,
        "supervised_turns": supervised,
        "images": images if has_images else None,
        "row_groups": row_groups,
        "size": size,
        "tail": (start, tail),
    }


def _count_supervised(
    url: str,
    size: int,
    tail: tuple[int, bytes],
    row_group: int,
    spans: dict[str, tuple[int, int]],
    hf_token: str | None,
) -> int:
    """Count supervised turns row by row; a row without a supervise list supervises every assistant message."""
    import pyarrow.parquet as pq

    columns = [p for p in spans if p.startswith("supervise.") or (p.startswith("messages.") and p.endswith(".role"))]
    chunks = [tail]
    for path in columns:
        begin, end = spans[path]
        offset, _, data = _fetch_range(url, hf_token, f"{begin}-{end - 1}")
        chunks.append((offset, data))
    table = pq.ParquetFile(_SparseFile(size, chunks)).read_row_group(row_group, columns=columns)
    total = 0
    for row in table.to_pylist():
        supervise = row.get("supervise")
        if supervise is None:
            supervise = [m for m in row["messages"] or [] if m["role"] == "assistant"]
        total += len(supervise)
    return total


def _validate_sample(
    url: str,
    footer: dict[str, Any],
    row_group: dict[str, int],
    contract: dict[str, Any],
    submission: dict[str, Any],
    hf_token: str | None,
) -> dict[str, Any]:
    """Download one row group and run the full deterministic validator on it."""
    import pyarrow.parquet as pq

    start, _, data = _fetch_range(url, hf_token, f"{row_group['start']}-{row_group['end'] - 1}")
    table = pq.ParquetFile(_SparseFile(footer["size"], [(start, data), footer["tail"]])).read_row_group(row_group["index"])
    with tempfile.TemporaryDirectory(prefix="sharerua_sample_") as td:
        root = Path(td)
        (root / "data").mkdir()
        pq.write_table(table, root / "data" / "sample-00000.parquet")
        (root / "contract.json").write_text(json.dumps(contract), encoding="utf-8")
        (root / "submission.json").write_text(json.dumps(submission), encoding="utf-8")
        return validate_dataset(root, write_report=False)


def _compare(label: str, reported: Any, actual: int, errors: list[str]) -> None:
    if reported != actual:
        errors.append(
            f"validation_report.json reports {reported} {label}, but the data on Hugging Face contains {actual:,}"
        )


def _compare_episodes(stats: dict[str, Any], rows: int, errors: list[str], warnings: list[str]) -> None:
    """Check reported episodes against hosted rows, where a long episode may be split into several window rows."""
    episodes, windows = stats.get("episodes"), stats.get("windows")
    if windows is None:
        _compare("episodes", episodes, rows, errors)
        return
    _compare("windows", windows, rows, errors)
    if not isinstance(episodes, int) or not 0 < episodes <= rows:
        errors.append(f"validation_report.json reports {episodes} episodes, which is impossible with {rows:,} hosted windows")
    elif episodes != rows:
        warnings.append(
            f"Hosted data has {rows:,} windows; how they group into {episodes:,} episodes is the contributor's own count"
        )


def _verify_parquet(
    base_url: str,
    shards: list[dict[str, Any]],
    stats: dict[str, Any],
    contract: dict[str, Any],
    submission: dict[str, Any],
    hf_token: str | None,
    errors: list[str],
    warnings: list[str],
    rng: random.Random,
) -> dict[str, Any]:
    import PIL.Image  # noqa: F401  (without Pillow the sample's images would only get a header check)

    paths = [str(s.get("path") or "") for s in shards]
    hashes = [str(s["sha256"]) for s in shards if s.get("sha256")]
    if len(set(paths)) != len(paths) or len(set(hashes)) != len(hashes):
        errors.append("validation_report.json lists the same Parquet shard more than once")
        return {}
    urls = [f"{base_url}/{quote(p)}" for p in paths]
    with ThreadPoolExecutor(max_workers=min(FOOTER_WORKERS, len(urls))) as pool:
        footers = list(pool.map(lambda u: _read_shard_footer(u, hf_token), urls))

    result: dict[str, Any] = {
        "rows": sum(f["rows"] for f in footers),
        "supervised_turns": sum(f["supervised_turns"] for f in footers),
    }
    _compare_episodes(stats, result["rows"], errors, warnings)
    _compare("supervised turns", stats.get("supervised_turns"), result["supervised_turns"], errors)
    if all(f["images"] is not None for f in footers):
        result["images"] = sum(f["images"] for f in footers)
        if stats.get("image_references") != result["images"]:
            warnings.append(
                f"validation_report.json reports {stats.get('image_references')} image references, "
                f"but the data on Hugging Face contains {result['images']:,}"
            )

    # Sampled at random so a contributor cannot know which rows will be re-validated.
    candidates = [
        (i, rg)
        for i, f in enumerate(footers)
        for rg in f["row_groups"]
        if rg["rows"] and rg["end"] - rg["start"] <= MAX_SAMPLE_ROW_GROUP_BYTES
    ]
    if not candidates:
        errors.append("No Parquet row group is small enough to sample for re-validation (limit 128 MiB)")
        return result
    sampled: list[str] = []
    sampled_rows = 0
    for i, rg in rng.sample(candidates, min(SAMPLE_ROW_GROUPS, len(candidates))):
        label = f"{paths[i]} row group {rg['index']}"
        report = _validate_sample(urls[i], footers[i], rg, contract, submission, hf_token)
        sampled.append(label)
        sampled_rows += int(report["stats"]["episodes"])
        if report["status"] != "PASS":
            details = "; ".join(report["errors"][:3])
            errors.append(f"Re-validating {label} failed with {report['error_count']} error(s): {details}")
    result["sampled"] = sampled
    result["sampled_rows"] = sampled_rows
    return result


def _verify_jsonl(
    base_url: str,
    expected_sha256: str | None,
    stats: dict[str, Any],
    hf_token: str | None,
    errors: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    def once() -> tuple[str, int, int]:
        digest = hashlib.sha256()
        rows = turns = total = 0
        with _open(f"{base_url}/rollouts.jsonl", hf_token) as resp:
            for line in iter(lambda: resp.readline(MAX_JSONL_LINE_BYTES + 1), b""):
                if len(line) > MAX_JSONL_LINE_BYTES:
                    raise ValueError("rollouts.jsonl contains a line larger than 256 MiB")
                total += len(line)
                if total > MAX_JSONL_BYTES:
                    raise ValueError("rollouts.jsonl is larger than 2 GiB; repack it as Parquet")
                digest.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                rows += 1
                supervise = row.get("supervise")
                if supervise is None:
                    supervise = [m for m in row.get("messages") or [] if m.get("role") == "assistant"]
                turns += len(supervise)
        return digest.hexdigest(), rows, turns

    sha256, rows, turns = _retry(once)
    if sha256 != expected_sha256:
        errors.append("rollouts.jsonl on Hugging Face does not match the SHA256 in validation_report.json")
    _compare_episodes(stats, rows, errors, warnings)
    _compare("supervised turns", stats.get("supervised_turns"), turns, errors)
    return {"rows": rows, "supervised_turns": turns}


def verify_hf_content(
    hf_dataset_id: str,
    hf_revision: str,
    report: dict[str, Any],
    contract: dict[str, Any],
    submission: dict[str, Any],
    errors: list[str],
    warnings: list[str],
    *,
    storage_format: str,
    hf_token: str | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Compare validation_report.json counts with the hosted data; append mismatches to errors."""
    stats = report.get("stats") if isinstance(report.get("stats"), dict) else {}
    base_url = f"https://huggingface.co/datasets/{hf_dataset_id}/resolve/{hf_revision}"
    result: dict[str, Any] = {"checked": True, "ok": False}
    before = len(errors)
    try:
        if storage_format == "custom_adapter":
            warnings.append(
                "Custom + Adapter counts come from the contributor's local sample and cannot be checked against Hugging Face"
            )
            return {"checked": False}
        if storage_format == "parquet":
            shards = [s for s in report.get("parquet_shards") or [] if isinstance(s, dict)]
            if not shards:
                errors.append("validation_report.json declares no Parquet shards")
            else:
                result.update(
                    _verify_parquet(
                        base_url, shards, stats, contract, submission, hf_token, errors, warnings,
                        rng or random.SystemRandom(),
                    )
                )
        else:
            expected = (report.get("hashes") or {}).get("rollouts_jsonl_sha256")
            result.update(_verify_jsonl(base_url, expected, stats, hf_token, errors, warnings))
    except ImportError:
        errors.append("Content check needs pyarrow and Pillow: pip install pyarrow Pillow")
    except Exception as exc:
        errors.append(f"Could not verify the data hosted on Hugging Face ({type(exc).__name__}: {exc})")
    result["ok"] = len(errors) == before
    return result
