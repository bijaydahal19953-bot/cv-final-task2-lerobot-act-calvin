"""Add missing per-episode stats count fields for LeRobot v2.1 datasets."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = args.root / "meta"
    episodes_path = meta / "episodes.jsonl"
    stats_path = meta / "episodes_stats.jsonl"
    backup_path = stats_path.with_suffix(stats_path.suffix + ".bak")

    lengths = {}
    with episodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                lengths[int(row["episode_index"])] = int(row["length"])

    if not backup_path.exists():
        shutil.copy2(stats_path, backup_path)

    tmp_path = stats_path.with_suffix(stats_path.suffix + ".tmp")
    patched_rows = 0
    patched_fields = 0
    with stats_path.open("r", encoding="utf-8") as src, tmp_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            episode_index = int(row["episode_index"])
            count = [lengths[episode_index]]
            changed = False
            for stats in row["stats"].values():
                if "count" not in stats:
                    stats["count"] = count
                    patched_fields += 1
                    changed = True
            if changed:
                patched_rows += 1
            dst.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    tmp_path.replace(stats_path)
    print(f"patched_rows={patched_rows} patched_fields={patched_fields} backup={backup_path}")


if __name__ == "__main__":
    main()
