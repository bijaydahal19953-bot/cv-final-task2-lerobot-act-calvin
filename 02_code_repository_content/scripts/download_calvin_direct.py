"""Download CALVIN LeRobot splits through the Hugging Face tree API.

This avoids `snapshot_download(..., recursive=True)`, which can hang behind some
mirrors or gateways. Files are downloaded directly into the target LeRobot root.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DEPS = ROOT / ".deps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))

import requests


DATASET_REPO = "xiaoma26/calvin-lerobot"
DEFAULT_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
DEFAULT_ROOT = Path("data/lerobot/xiaoma26")
META_FILES = [
    "conversion.json",
    "episodes.jsonl",
    "episodes_stats.jsonl",
    "info.json",
    "modality.json",
    "tasks.jsonl",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=DATASET_REPO)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--splits", nargs="+", default=["B"], choices=["A", "B", "C", "D"])
    parser.add_argument("--out-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--metadata-only", action="store_true")
    return parser.parse_args()


def get_json(url: str) -> list[dict]:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.json()


def tree_url(endpoint: str, repo_id: str, path: str) -> str:
    return f"{endpoint}/api/datasets/{repo_id}/tree/main/{quote(path)}?recursive=false"


def resolve_url(endpoint: str, repo_id: str, path: str) -> str:
    return f"{endpoint}/datasets/{repo_id}/resolve/main/{quote(path)}"


def list_dirs(endpoint: str, repo_id: str, path: str) -> list[str]:
    rows = get_json(tree_url(endpoint, repo_id, path))
    return [row["path"] for row in rows if row["type"] == "directory"]


def list_files(endpoint: str, repo_id: str, path: str) -> list[dict]:
    rows = get_json(tree_url(endpoint, repo_id, path))
    return [row for row in rows if row["type"] == "file"]


def expected_size(row: dict) -> int:
    return int(row.get("lfs", {}).get("size") or row.get("size") or 0)


def download_file(endpoint: str, repo_id: str, remote_path: str, out_path: Path, size: int | None = None) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if size and out_path.exists() and out_path.stat().st_size == size:
        return "skip"

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    url = resolve_url(endpoint, repo_id, remote_path)
    for attempt in range(1, 6):
        try:
            with requests.get(url, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                with tmp_path.open("wb") as f:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if size and tmp_path.stat().st_size != size:
                raise OSError(f"size mismatch for {remote_path}: {tmp_path.stat().st_size} != {size}")
            tmp_path.replace(out_path)
            return "download"
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 * attempt)
    return "failed"


def download_split(args: argparse.Namespace, split: str) -> None:
    dst_root = args.out_root / f"calvin_split{split}"
    meta_root = dst_root / "meta"
    data_root = dst_root / "data"
    meta_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)

    print(f"split{split}: metadata", flush=True)
    for name in META_FILES:
        remote = f"split{split}/meta/{name}"
        row = {"size": None}
        download_file(args.endpoint, args.repo_id, remote, meta_root / name, row["size"])

    if args.metadata_only:
        print(f"split{split}: {dst_root}", flush=True)
        return

    chunk_dirs = list_dirs(args.endpoint, args.repo_id, f"split{split}/data")
    files: list[tuple[str, Path, int]] = []
    total_size = 0
    for chunk in chunk_dirs:
        chunk_name = Path(chunk).name
        for row in list_files(args.endpoint, args.repo_id, chunk):
            size = expected_size(row)
            total_size += size
            files.append((row["path"], data_root / chunk_name / Path(row["path"]).name, size))

    print(f"split{split}: {len(files)} parquet files, {total_size / (1024 ** 3):.2f} GiB", flush=True)

    done = 0
    downloaded = 0
    with futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {
            executor.submit(download_file, args.endpoint, args.repo_id, remote, local, size): (remote, size)
            for remote, local, size in files
        }
        for future in futures.as_completed(future_map):
            remote, size = future_map[future]
            status = future.result()
            done += 1
            if status == "download":
                downloaded += size
            if done == 1 or done % 100 == 0 or done == len(files):
                print(
                    json.dumps(
                        {
                            "split": split,
                            "done": done,
                            "total": len(files),
                            "downloaded_gib": round(downloaded / (1024 ** 3), 3),
                            "last": remote,
                            "status": status,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    print(f"split{split}: {dst_root}", flush=True)


def main() -> None:
    args = parse_args()
    for split in args.splits:
        download_split(args, split)


if __name__ == "__main__":
    main()
