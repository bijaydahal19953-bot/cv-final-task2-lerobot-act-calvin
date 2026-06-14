"""Evaluate a trained LeRobot policy on a dataset with offline Action L1.

The metric compares the first predicted action in the ACT chunk against the
dataset action at the same frame. This is a zero-shot imitation metric for a
held-out split such as CALVIN splitD.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", default="xiaoma26/calvin_splitD")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def tensor_batch_to_device(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items() if torch.is_tensor(value)}


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ds = LeRobotDataset(repo_id=args.repo_id, root=args.dataset_root)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    policy = ACTPolicy.from_pretrained(args.checkpoint)
    policy.to(device)
    policy.eval()

    total_abs = torch.zeros(7, dtype=torch.float64)
    total_count = 0
    batches = 0
    start = time.time()

    with torch.no_grad():
        for batch in loader:
            if args.max_batches is not None and batches >= args.max_batches:
                break

            gt = batch["action"].to(device, non_blocking=True)
            model_batch = tensor_batch_to_device(batch, device)
            pred_chunk = policy.predict_action_chunk(model_batch)
            pred = pred_chunk[:, 0, :]
            err = (pred - gt).abs().detach().double().cpu()
            total_abs += err.sum(dim=0)
            total_count += err.shape[0]
            batches += 1

            if batches % 100 == 0:
                mean_l1 = (total_abs.sum() / (total_count * 7)).item()
                print(
                    f"batches={batches} frames={total_count} mean_action_l1={mean_l1:.6f}",
                    flush=True,
                )

    per_dim = (total_abs / max(total_count, 1)).tolist()
    mean_l1 = float(total_abs.sum().item() / max(total_count * 7, 1))
    result = {
        "checkpoint": str(args.checkpoint),
        "dataset_root": str(args.dataset_root),
        "frames": int(total_count),
        "batches": int(batches),
        "batch_size": int(args.batch_size),
        "mean_action_l1": mean_l1,
        "mean_l1_per_dimension": {f"action_{i}": float(v) for i, v in enumerate(per_dim)},
        "elapsed_s": time.time() - start,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
