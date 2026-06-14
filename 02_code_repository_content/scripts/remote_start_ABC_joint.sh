cd /root/autodl-tmp/cv-final || exit 1
mkdir -p logs .cache/huggingface .cache/datasets .cache/tmp

cat > scripts/start_ABC_joint_worker.sh <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cv-final

export HF_HOME=/root/autodl-tmp/cv-final/.cache/huggingface
export HF_DATASETS_CACHE=/root/autodl-tmp/cv-final/.cache/datasets
export TMPDIR=/root/autodl-tmp/cv-final/.cache/tmp
export WANDB_MODE=disabled

echo "== start ABC joint worker $(date '+%F %T') =="

for split in A B C; do
  root="data/lerobot/xiaoma26/calvin_split${split}"
  echo "== check split${split} =="
  /root/miniconda3/bin/python - "$root" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
info = json.loads((root / "meta/info.json").read_text())
features = sorted(info.get("features", {}).keys())
print("version", info.get("codebase_version"))
print("episodes", info.get("total_episodes"))
print("frames", info.get("total_frames"))
print("features", features)
needed = {"action", "observation.state", "observation.images.image", "observation.images.wrist_image"}
missing = sorted(needed - set(features))
if info.get("codebase_version") != "v3.0" or missing:
    raise SystemExit(f"dataset not ready: {root}, missing={missing}")
PY
done

abc_root="data/lerobot/xiaoma26/calvin_splitABC"
if [ ! -f "$abc_root/meta/info.json" ]; then
  echo "== merge A+B+C $(date '+%F %T') =="
  rm -rf "${abc_root}_failed" 2>/dev/null || true
  if [ -e "$abc_root" ]; then
    mv "$abc_root" "${abc_root}_failed"
  fi
  cat > logs/merge_ABC_config.yaml <<'YAML'
new_repo_id: xiaoma26/calvin_splitABC
new_root: data/lerobot/xiaoma26/calvin_splitABC
push_to_hub: false
operation:
  type: merge
  repo_ids:
    - xiaoma26/calvin_splitA
    - xiaoma26/calvin_splitB
    - xiaoma26/calvin_splitC
  roots:
    - data/lerobot/xiaoma26/calvin_splitA
    - data/lerobot/xiaoma26/calvin_splitB
    - data/lerobot/xiaoma26/calvin_splitC
YAML
  /root/miniconda3/bin/lerobot-edit-dataset --config_path=logs/merge_ABC_config.yaml
else
  echo "== ABC dataset already exists, skip merge =="
fi

echo "== probe ABC =="
/root/miniconda3/bin/python - "$abc_root" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
info = json.loads((root / "meta/info.json").read_text())
print("version", info.get("codebase_version"))
print("episodes", info.get("total_episodes"))
print("frames", info.get("total_frames"))
print("parquet_count", sum(1 for _ in root.glob("data/**/*.parquet")))
print("features", sorted(info.get("features", {}).keys()))
PY

out="outputs/train/act_calvin_ABC_joint_60k"
if [ -d "$out/checkpoints/060000" ]; then
  echo "== ABC joint already has 060000 checkpoint, skip train =="
  exit 0
fi

echo "== train ABC joint $(date '+%F %T') =="
/root/miniconda3/bin/lerobot-train \
  --dataset.repo_id=xiaoma26/calvin_splitABC \
  --dataset.root="$abc_root" \
  --dataset.video_backend=torchcodec \
  --policy.type=act \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.push_to_hub=false \
  --output_dir="$out" \
  --job_name=act_calvin_ABC_joint_60k \
  --batch_size=32 \
  --steps=60000 \
  --num_workers=8 \
  --save_checkpoint=true \
  --save_freq=10000 \
  --log_freq=100 \
  --wandb.enable=false

echo "== finish ABC joint worker $(date '+%F %T') =="
SH

chmod +x scripts/start_ABC_joint_worker.sh
nohup bash scripts/start_ABC_joint_worker.sh > logs/train_ABC_joint_60k.log 2>&1 &
echo $! > logs/train_ABC_joint_60k.pid
echo "ABC_JOINT_PID:$(cat logs/train_ABC_joint_60k.pid)"
