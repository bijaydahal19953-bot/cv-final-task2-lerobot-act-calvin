cd /root/autodl-tmp/cv-final || exit 1
mkdir -p logs outputs/train .cache/huggingface .cache/datasets .cache/tmp .cache/torch

export HF_HOME=/root/autodl-tmp/cv-final/.cache/huggingface
export HF_DATASETS_CACHE=/root/autodl-tmp/cv-final/.cache/datasets
export TMPDIR=/root/autodl-tmp/cv-final/.cache/tmp
export TORCH_HOME=/root/autodl-tmp/cv-final/.cache/torch
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cat > logs/train_B_full.command.txt <<'EOF'
/root/miniconda3/bin/lerobot-train \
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
EOF

nohup /root/miniconda3/bin/lerobot-train \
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
  --wandb.enable=false \
  > logs/train_B_full.log 2>&1 &

echo $! > logs/train_B_full.pid
echo "TRAIN_B_FULL_PID:$(cat logs/train_B_full.pid)"
