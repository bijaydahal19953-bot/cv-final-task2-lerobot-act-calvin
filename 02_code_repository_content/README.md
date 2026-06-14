# CALVIN / LeRobot ACT Cross-environment Generalization

This repository contains the code for Task 2 of the computer vision final assignment: evaluating ACT policy generalization on CALVIN environments.

## Task

Train and compare two LeRobot ACT policies:

- B-only ACT: trained only on CALVIN splitB.
- ABC-joint ACT: trained on mixed splitA + splitB + splitC.

Both models are evaluated zero-shot on the unseen splitD environment using offline Action L1.

## Environment

The experiments were run on AutoDL with CUDA and LeRobot 0.5.1. Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

The original dataset is `xiaoma26/calvin-lerobot`. The source data is in LeRobot v2.1 format and was converted to LeRobot v3.0 before training.

## Data Preparation

Main preprocessing scripts:

```bash
python scripts/download_calvin_direct.py
python scripts/fix_v21_stats_counts.py --root data/lerobot/xiaoma26/calvin_splitB
python scripts/patch_v3_image_stats.py --root data/lerobot/xiaoma26/calvin_splitB
python scripts/standardize_calvin_v3_keys.py --root data/lerobot/xiaoma26/calvin_splitB
python scripts/probe_lerobot_dataset.py --root data/lerobot/xiaoma26/calvin_splitB
```

The final datasets used in the experiment were:

- `xiaoma26/calvin_splitB`
- `xiaoma26/calvin_splitABC`
- `xiaoma26/calvin_splitD`

## Training Commands

B-only ACT:

```bash
WANDB_MODE=disabled lerobot-train \
  --dataset.repo_id=xiaoma26/calvin_splitB \
  --dataset.root=data/lerobot/xiaoma26/calvin_splitB \
  --dataset.video_backend=torchcodec \
  --policy.type=act \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/act_calvin_B_baseline_60k \
  --job_name=act_calvin_B_baseline_60k \
  --batch_size=32 \
  --steps=60000 \
  --num_workers=8 \
  --save_checkpoint=true \
  --save_freq=10000 \
  --log_freq=100 \
  --wandb.enable=false
```

ABC-joint ACT:

```bash
WANDB_MODE=disabled lerobot-train \
  --dataset.repo_id=xiaoma26/calvin_splitABC \
  --dataset.root=data/lerobot/xiaoma26/calvin_splitABC \
  --dataset.video_backend=torchcodec \
  --policy.type=act \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/act_calvin_ABC_joint_60k \
  --job_name=act_calvin_ABC_joint_60k \
  --batch_size=32 \
  --steps=60000 \
  --num_workers=8 \
  --save_checkpoint=true \
  --save_freq=10000 \
  --log_freq=100 \
  --wandb.enable=false
```

## Evaluation Command

Evaluate a checkpoint on splitD:

```bash
python scripts/eval_policy_action_l1.py \
  --checkpoint outputs/train/act_calvin_B_baseline_60k/checkpoints/060000/pretrained_model \
  --dataset-root data/lerobot/xiaoma26/calvin_splitD \
  --out outputs/eval/B_on_D_action_l1.json \
  --batch-size 64 \
  --num-workers 4
```

For ABC-joint, replace the checkpoint and output path:

```bash
python scripts/eval_policy_action_l1.py \
  --checkpoint outputs/train/act_calvin_ABC_joint_60k/checkpoints/060000/pretrained_model \
  --dataset-root data/lerobot/xiaoma26/calvin_splitD \
  --out outputs/eval/ABC_on_D_action_l1.json \
  --batch-size 64 \
  --num-workers 4
```

## Results

| Model | Train data | Test data | Action L1 |
| --- | --- | --- | ---: |
| B-only ACT | splitB | splitD | 0.7245 |
| ABC-joint ACT | splitA + splitB + splitC | splitD | 0.5150 |

The ABC-joint model reduces the splitD Action L1 by about 28.9% relative to the B-only baseline.

## Model Weights

The trained weights are provided separately as:

```text
task2_remote_artifacts_20260611.tar.gz
```

The archive contains:

- `outputs/train/act_calvin_B_baseline_60k/checkpoints/060000/pretrained_model`
- `outputs/train/act_calvin_ABC_joint_60k/checkpoints/060000/pretrained_model`
- splitD evaluation JSON files and logs
