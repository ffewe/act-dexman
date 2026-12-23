#!/usr/bin/env bash
# ACT policy 服务。客户端负责所有硬件、回位、使能及动作执行。
set -eu
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python3}"
if [[ "${1:-}" == server ]]; then shift; fi
export DEXMAN_LEROBOT_ROOT="${DEXMAN_LEROBOT_ROOT:-$HOME/Dexman_Lerobot}"
sdk="$DEXMAN_LEROBOT_ROOT/submodules/dexman_inference_sdk"
schema="$DEXMAN_LEROBOT_ROOT/packages/lerobot_policy_dexman"
[[ -f "$sdk/dexman_inference_sdk/server.py" ]] || { echo "Missing SDK in $sdk" >&2; exit 1; }
abi="$(env -u LD_PRELOAD "$python_bin" -S -c 'import sys; print("cp%d%d" % sys.version_info[:2])')"
deps="$HOME/.local/share/act-dexman/inference/$abi"
export PYTHONPATH="$sdk:$schema:$deps:$root${PYTHONPATH:+:$PYTHONPATH}"
# PyTorch can load cuDNN components lazily on the first convolution.
cudnn_dir="$(env -u LD_PRELOAD "$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cudnn/lib")')"
if [[ -f "$cudnn_dir/libcudnn_graph.so.9" ]]; then
  export LD_LIBRARY_PATH="$cudnn_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# 训练配置。ft 请指定包含权重和 dataset_stats.pkl 的 ACT_CKPT_DIR。
export ACT_MODEL_TYPE="${ACT_MODEL_TYPE:-auto}"
export ACT_CKPT_DIR="${ACT_CKPT_DIR:-$root/ckpt/peg-in-hole_visual}"
export ACT_CKPT_NAME="${ACT_CKPT_NAME:-policy_best.ckpt}"
export ACT_TASK_NAME="${ACT_TASK_NAME:-real_dexman}"
export ACT_CHUNK_SIZE="${ACT_CHUNK_SIZE:-100}"
export ACT_KL_WEIGHT="${ACT_KL_WEIGHT:-10}"
export ACT_HIDDEN_DIM="${ACT_HIDDEN_DIM:-512}"
export ACT_DIM_FEEDFORWARD="${ACT_DIM_FEEDFORWARD:-3200}"
export ACT_DEVICE="${ACT_DEVICE:-cuda}"

# 每次请求返回新动作块，客户端按 30 Hz 缓冲并执行前 N 步。
export ACT_QUERY_FREQUENCY="${ACT_QUERY_FREQUENCY:-40}"
export ACT_VERBOSE="${ACT_VERBOSE:-False}"
export ACT_SERVER_HOST="${ACT_SERVER_HOST:-127.0.0.1}"
export ACT_SERVER_PORT="${ACT_SERVER_PORT:-8780}"
if [[ "${1:-}" == replay ]]; then
  shift
  export PYTHONPATH="$DEXMAN_LEROBOT_ROOT/packages/lerobot_teleoperator_quest:$PYTHONPATH"
  exec env -u LD_PRELOAD "$python_bin" -B "$root/replay_act_sdk.py" "$@"
fi
exec env -u LD_PRELOAD "$python_bin" -B -u "$root/act_inference_server.py" "$@"
