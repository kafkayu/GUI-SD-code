#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mode="${1:---smoke}"
case "$mode" in --check|--smoke|--train) ;; *)
  echo 'Usage: bash GUI-SD_scripts/run_a800_1.sh [--check|--smoke|--train]' >&2
  exit 2
esac

work="${WORK_ROOT:-/home/ma-user/work}"
data="${GUI_SD_DATA:-$work/data/gui-sd}"
model="${MODEL_PATH:-$work/models/qwen3.5-4B}"
python_bin="${PYTHON:-python}"
train_gpus="${TRAIN_GPUS:-0,1,2,3,4,5,6}"
rollout_gpu="${ROLLOUT_GPU:-7}"
port="${ROLLOUT_PORT:-8192}"
run="${RUN_DIR:-$work/validopd_runs/a800-1/gui-sd-qwen35-4b/$(date +%Y%m%d-%H%M%S)-$$}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-10000}"
mkdir -p "$run"

limit=()
step_args=()
if [[ "$mode" == --smoke ]]; then
  limit=(--limit 28)
  step_args=(--max_steps 1 --gradient_accumulation_steps 1 --save_strategy no)
fi
"$python_bin" GUI-SD_scripts/prepare_a800_data.py --input "$data/anno.jsonl" \
  --images "$data/images" --output "$run/train.jsonl" "${limit[@]}"
"$python_bin" - "$model" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
config = json.loads((root / 'config.json').read_text())
if (config.get('model_type') != 'qwen3_5' or not config.get('vision_config')
        or config.get('text_config', {}).get('hidden_size') != 2560
        or not list(root.glob('*.safetensors'))):
    raise SystemExit(f'Expected a complete Qwen3.5-4B multimodal checkpoint at {root}')
print(f'Qwen3.5-4B: {root}')
PY
if [[ "$mode" == --check ]]; then exit 0; fi

IFS=, read -r -a train_devices <<< "$train_gpus"
if [[ ",$train_gpus," == *",$rollout_gpu,"* ]]; then
  echo 'Training and rollout must use distinct GPUs.' >&2
  exit 2
fi
"$python_bin" - "$port" <<'PY'
import socket
import sys
from importlib.metadata import version
from transformers import Qwen3_5ForConditionalGeneration
from swift.rlhf_trainers.opsd_trainer import OPSDTrainer

with socket.socket() as sock:
    sock.bind(('127.0.0.1', int(sys.argv[1])))
for name in ('torch', 'transformers', 'trl', 'vllm', 'deepspeed'):
    print(f'{name}={version(name)}')
PY

setsid env -u NPROC_PER_NODE -u NNODES -u NODE_RANK CUDA_VISIBLE_DEVICES="$rollout_gpu" \
  "$python_bin" -m swift.cli.main rollout \
  --model "$model" --model_type qwen3_5 --enable_thinking false \
  --vllm_gpu_memory_utilization 0.8 --vllm_max_model_len 20000 \
  --vllm_data_parallel_size 1 --host 127.0.0.1 --port "$port" \
  >"$run/rollout.log" 2>&1 &
rollout_pid=$!
trap 'kill -- "-$rollout_pid" 2>/dev/null || true; wait "$rollout_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for ((waited=0; waited<600; waited+=2)); do
  if ! kill -0 "$rollout_pid" 2>/dev/null; then
    echo "Rollout stopped. See $run/rollout.log" >&2
    exit 1
  fi
  if curl --noproxy '*' --max-time 2 -fsS "http://127.0.0.1:$port/health/" >/dev/null 2>&1; then break; fi
  sleep 2
done
if ((waited>=600)); then
  echo "Rollout startup timed out. See $run/rollout.log" >&2
  exit 1
fi
echo "[train] Outputs: $run"
CUDA_VISIBLE_DEVICES="$train_gpus" NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 \
  MASTER_PORT="${MASTER_PORT:-29619}" NPROC_PER_NODE="${#train_devices[@]}" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$python_bin" -m swift.cli.main rlhf \
  --model "$model" --model_type qwen3_5 --enable_thinking false \
  --teacher_model "$model" --teacher_model_type qwen3_5 \
  --rlhf_type gkd --use_opsd true --seq_kd false --lmbda 1 --beta 1 \
  --dataset "$run/train.jsonl" --train_type full --torch_dtype bfloat16 \
  --num_train_epochs 2 --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
  --learning_rate 2.5e-6 --warmup_ratio 0.05 --max_length 20000 --max_completion_length 128 \
  --deepspeed zero2 --teacher_deepspeed zero3 --attn_impl flash_attn \
  --use_vllm true --vllm_mode server --vllm_server_host 127.0.0.1 --vllm_server_port "$port" \
  --opsd_mask_dir "$run/teacher_masks" --opsd_mask_mode gaussian --opsd_hint_mode hint \
  --opsd_token_weight_mode uniform-entropy --opsd_non_digit_weight 0.1 --opsd_ema_decay 0.95 \
  --logging_steps 1 --dataloader_num_workers 4 --dataset_num_proc 4 \
  --save_steps 10 --save_total_limit 3 --save_only_model true --report_to none \
  --output_dir "$run/checkpoints" "${step_args[@]}"
