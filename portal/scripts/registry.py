"""Load the benchmark registry (portal/registry/index.json + portal/registry/benchmarks/<id>.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def registry_dir(repo_root: Path) -> Path:
    return repo_root.resolve() / "portal" / "registry"


def load_registry(repo_root: Path) -> dict[str, Any]:
    """Return {"version", "wave1_policy", "ecosystem_links", "reference_public_sources", "benchmarks": [...]}.

    Benchmarks listed in index.json "benchmark_order" come first; any other
    registry/benchmarks/<id>.json file (e.g. a newly proposed benchmark) is
    appended in alphabetical order, so proposing a benchmark only requires
    adding one file.
    """
    reg = registry_dir(repo_root)
    index_path = reg / "index.json"
    bench_dir = reg / "benchmarks"

    index: dict[str, Any] = {}
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))

    files: dict[str, Path] = {}
    if bench_dir.is_dir():
        files = {p.stem: p for p in sorted(bench_dir.glob("*.json"))}

    order = [bid for bid in index.get("benchmark_order", []) if bid in files]
    order += sorted(bid for bid in files if bid not in set(order))

    benchmarks: list[dict[str, Any]] = []
    for bid in order:
        bench = json.loads(files[bid].read_text(encoding="utf-8"))
        if bench.get("id") != bid:
            raise ValueError(
                f"registry/benchmarks/{bid}.json declares id {bench.get('id')!r}; the file name must match the id"
            )
        benchmarks.append(bench)

    registry = {k: v for k, v in index.items() if k != "benchmark_order"}
    registry["benchmarks"] = benchmarks
    return registry


def registry_exists(repo_root: Path) -> bool:
    reg = registry_dir(repo_root)
    return (reg / "index.json").exists() or (reg / "benchmarks").is_dir()


def load_verified_registry(repo_root: Path) -> dict[str, Any]:
    """Load maintainer-only certification records from registry/verified.json."""
    path = registry_dir(repo_root) / "verified.json"
    default = {
        "schema_version": "sharerua.verified.v1",
        "collection_url": "https://huggingface.co/shareRUA",
        "entries": {},
    }
    if not path.exists():
        return default
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return default
    entries = raw.get("entries")
    return {
        "schema_version": str(raw.get("schema_version") or "sharerua.verified.v1"),
        "collection_url": str(raw.get("collection_url") or "https://huggingface.co/shareRUA"),
        "entries": entries if isinstance(entries, dict) else {},
    }
