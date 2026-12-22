"""Extract OpenETA's review sample from the repo root using Python 3.10+.

pip install "pyarrow>=26" huggingface_hub Pillow
python contributions/openeta/converter.py --out workspace/openeta/staging
python datakit/scripts/validate.py workspace/openeta
python datakit/scripts/build_review.py workspace/openeta --max-episodes 4 --max-turns 0 --seed 42

Use --snapshot DIR with a local copy of manifest.json and the selected shards.
Use --group LIBERO-Pro/Kimi-K3.1-Pro for one whole folder, or --all for
the entire release (~179 GB of downloads plus unpacked frames). For these
exports the controller and observation format depend on the source recipe.
Each input row remains one window with its own supervision and episode ID.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "datakit/scripts/parquet_io.py").is_file())
sys.path.insert(0, str(ROOT))
from datakit.scripts.parquet_io import decode_parquet_row

DATASET = "SII-ZhangYiFei/OpenETA-ShareRUA"
REVISION = "e6f273c2e8df8f96c77db8a6018a7ba8f3126d3d"
MANIFEST = "e78770555e9a151c0e9a7e57fc93883f5f12841add99dbe4062a34310f0d1dd2"
# Zero-based row numbers within immutable, digest-checked shards.
SAMPLE = {
    "LIBERO-Long/ETA0/eval-rollout-01345.parquet": 0,
    "LIBERO-Pro/PEAR/eval-rollout-11518.parquet": 0,
    "LIBERO-Pro/Qwen3.8-27B-Base/eval-rollout-00506.parquet": 1,
    "LIBERO-Pro/Kimi-K3.1-Pro/eval-rollout-00620.parquet": 2,
}


def fetch(name, digest, snapshot):
    if snapshot:
        path = snapshot / name
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(DATASET, name, repo_type="dataset", revision=REVISION))
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("workspace/openeta/staging"))
    parser.add_argument("--snapshot", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--group", help="Exact benchmark/model folder from the manifest")
    mode.add_argument("--all", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(fetch("manifest.json", MANIFEST, args.snapshot).read_bytes())
    files = {f["path"]: f for f in manifest["files"]}
    sample = not (args.group or args.all)
    if args.group and args.group not in manifest["groups"]:
        parser.error("Unknown folder. Choose from " + ", ".join(manifest["groups"]))
    names = list(SAMPLE) if sample else [
        k for k in files if args.all or k.rsplit("/", 1)[0] == args.group
    ]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "rollouts.jsonl").exists() or (out / "frames").exists():
        parser.error("Choose an empty output directory for the extracted data")
    count = 0
    with (out / "rollouts.jsonl.partial").open("x", encoding="utf-8") as stream:
        for name in names:
            info = files[name]
            shard = pq.ParquetFile(fetch(name, info["sha256"], args.snapshot))
            if shard.metadata.num_rows != info["rows"]:
                raise ValueError(f"Row count mismatch in {name}")
            for i, batch in enumerate(shard.iter_batches(batch_size=1, use_threads=False)):
                if sample and i != SAMPLE[name]:
                    continue
                row = batch.to_pylist()[0]
                if row["split"] != "eval" or (sample and row["success"] is not True):
                    raise ValueError(f"Unexpected split or outcome in {name} at {i}")
                episode, _ = decode_parquet_row(row, write_images_root=out)
                stream.write(json.dumps(episode, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
                if sample:
                    break
    expected = len(SAMPLE) if sample else sum(files[k]["rows"] for k in names)
    if count != expected:
        raise ValueError(f"Expected {expected} rows, found {count}")
    if out != HERE:
        for name in ("contract.json", "submission.json", "converter.py"):
            shutil.copyfile(HERE / name, out / name)
    (out / "rollouts.jsonl.partial").rename(out / "rollouts.jsonl")
    print(f"Wrote {count} windows to {out}")


if __name__ == "__main__":
    main()
