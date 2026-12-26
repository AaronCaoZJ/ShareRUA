"""Sync the audited static portal to the private preview Space in one commit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

SPACE = "shareRUA/portal-preview"
SITE = Path(__file__).resolve().parents[1] / "site"
REQUIRED = ("index.html", "data/catalog.json", "data/catalog.js", "assets/impact.js", "assets/impact.css")


def site_files(root: Path, remote_names: set[str]) -> list[str]:
    """Publish only site assets and files referenced by this catalog."""
    root = root.resolve()
    names = set(REQUIRED)
    names.update(p.relative_to(root).as_posix() for p in (root / "assets").rglob("*") if p.is_file())
    catalog = json.loads((root / "data/catalog.json").read_text(encoding="utf-8"))
    rows = catalog["datasets"]
    if not any(not d.get("is_example") for d in rows):
        raise ValueError("Empty community catalog")
    if not catalog.get("impact", {}).get("repos"):
        raise ValueError("Missing public HF metrics. Build with --fetch-impact.")
    for row in rows:
        review = row.get("review_url")
        if not review and f"reviews/{row['slug']}.html" in remote_names:
            raise ValueError(f"Missing previously published preview for {row['slug']}")
        for key, folder, suffix in (("review_url", "reviews", ".html"), ("contract_url", "contracts", ".json")):
            name = row.get(key)
            if name:
                if Path(name).parent != Path(folder) or not name.endswith(suffix):
                    raise ValueError(f"Unexpected {key}: {name}")
                names.add(name)
    if catalog.get("featured_showcase_url"):
        names.add("reviews/_featured_showcase.html")
    for name in names:
        path = root / name
        if path.resolve() != path.absolute() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing, empty or linked portal file: {name}")
    return sorted(names)


def unchanged(path: Path, remote) -> bool:
    if not remote or path.stat().st_size != remote.size:
        return False
    data = path.read_bytes()
    if remote.lfs:
        return hashlib.sha256(data).hexdigest() == remote.lfs.sha256
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == remote.blob_id


def main():
    from huggingface_hub import CommitOperationAdd, HfApi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    token = os.getenv("HF_WRITE_TOKEN")
    if not args.dry_run and not token:
        raise RuntimeError("HF_WRITE_TOKEN is required for publication")
    api = HfApi(token=token or None)
    info = api.space_info(SPACE, files_metadata=True)
    if not info.private or info.sdk != "static" or not info.sha:
        raise RuntimeError("Expected a private static preview Space with an existing revision")
    remote = {f.rfilename: f for f in info.siblings}
    names = site_files(SITE, set(remote))
    changed = [name for name in names if not unchanged(SITE / name, remote.get(name))]
    print(f"{SPACE} at {info.sha}: {len(changed)} changed of {len(names)} files")
    if args.dry_run or not changed:
        return
    result = api.create_commit(
        repo_id=SPACE, repo_type="space", revision="main", parent_commit=info.sha,
        commit_message=f"Sync ShareRUA portal from {os.environ['GITHUB_SHA'][:12]}",
        operations=[CommitOperationAdd(path_in_repo=n, path_or_fileobj=SITE / n) for n in changed],
    )
    print(f"Published {result.oid} to https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
