#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/cv-final
mkdir -p outputs/eval logs scripts

cat > scripts/run_D_eval_worker.sh <<'SH'
#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/cv-final
mkdir -p outputs/eval logs

echo "[eval] B_on_D start $(date)" | tee logs/eval_D_worker.status
/root/miniconda3/bin/python scripts/eval_policy_action_l1.py \
  --checkpoint outputs/train/act_calvin_B_baseline_60k/checkpoints/060000/pretrained_model \
  --dataset-root data/lerobot/xiaoma26/calvin_splitD \
  --out outputs/eval/B_on_D_action_l1.json \
  --batch-size 64 \
  --num-workers 4 \
  > logs/eval_B_on_D.log 2>&1
echo "[eval] B_on_D done $(date)" | tee -a logs/eval_D_worker.status

echo "[eval] ABC_on_D start $(date)" | tee -a logs/eval_D_worker.status
/root/miniconda3/bin/python scripts/eval_policy_action_l1.py \
  --checkpoint outputs/train/act_calvin_ABC_joint_60k/checkpoints/060000/pretrained_model \
  --dataset-root data/lerobot/xiaoma26/calvin_splitD \
  --out outputs/eval/ABC_on_D_action_l1.json \
  --batch-size 64 \
  --num-workers 4 \
  > logs/eval_ABC_on_D.log 2>&1
echo "[eval] ABC_on_D done $(date)" | tee -a logs/eval_D_worker.status
SH

chmod +x scripts/run_D_eval_worker.sh

ps -eo pid,comm,args | awk '$2 ~ /python/ && $0 ~ /eval_policy_action_l1.py/' >/tmp/cv_eval_running.txt
if [ -s /tmp/cv_eval_running.txt ]; then
  echo "ALREADY_RUNNING"
  cat /tmp/cv_eval_running.txt
  exit 0
fi

nohup bash scripts/run_D_eval_worker.sh > logs/eval_D_worker.log 2>&1 &
echo $! > logs/eval_D_worker.pid
echo "STARTED pid=$(cat logs/eval_D_worker.pid)"
