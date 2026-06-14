"""Patch missing image stats after converting the CALVIN v2.1 split to LeRobot v3.0."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path("data/lerobot/xiaoma26/calvin_splitB")
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    stats_path = root / "meta/stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    total_frames = int(info["total_frames"])

    image_stats = {
        "min": [[[0.0]], [[0.0]], [[0.0]]],
        "max": [[[1.0]], [[1.0]], [[1.0]]],
        "mean": [[[0.485]], [[0.456]], [[0.406]]],
        "std": [[[0.229]], [[0.224]], [[0.225]]],
        "count": [total_frames],
    }

    patched = []
    for key, feature in info["features"].items():
        if feature.get("dtype") == "image" and key not in stats:
            stats[key] = image_stats
            patched.append(key)

    stats_path.write_text(json.dumps(stats, indent=4), encoding="utf-8")
    print(f"patched={patched} total_frames={total_frames}")


if __name__ == "__main__":
    main()
