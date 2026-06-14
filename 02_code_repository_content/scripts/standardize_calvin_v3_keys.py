"""Rename CALVIN v3 dataset fields to LeRobot policy-standard keys."""

from __future__ import annotations

import json
import argparse
from pathlib import Path

import pandas as pd


RENAME = {
    "actions": "action",
    "state": "observation.state",
    "image": "observation.images.image",
    "wrist_image": "observation.images.wrist_image",
}


def rename_dict_keys(data: dict) -> tuple[dict, list[str]]:
    changed = []
    for old, new in RENAME.items():
        if old in data and new not in data:
            data[new] = data.pop(old)
            changed.append(f"{old}->{new}")
    return data, changed


def patch_json(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "features" in data:
        _, changed = rename_dict_keys(data["features"])
    else:
        _, changed = rename_dict_keys(data)
    path.write_text(json.dumps(data, indent=4), encoding="utf-8")
    print(f"{path}: {changed}")


def patch_parquet(path: Path) -> bool:
    df = pd.read_parquet(path)
    columns = {old: new for old, new in RENAME.items() if old in df.columns and new not in df.columns}
    if not columns:
        return False
    df = df.rename(columns=columns)
    df.to_parquet(path, index=False)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/lerobot/xiaoma26/calvin_splitB"))
    args = parser.parse_args()
    root = args.root

    patch_json(root / "meta/info.json")
    patch_json(root / "meta/stats.json")

    changed = 0
    for path in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        if patch_parquet(path):
            changed += 1
        if changed and changed % 50 == 0:
            print(f"patched_parquet_files={changed}", flush=True)
    print(f"patched_parquet_files={changed}")


if __name__ == "__main__":
    main()
