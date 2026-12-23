#!/usr/bin/env bash
# 用法 bash deploy_act_16d_local.sh [dry-run|observe|live|hands-check|check] [部署参数...]
set -eu
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-dry-run}"
case "$mode" in
  dry-run) flags=(--dry-run) ;;
  observe) flags=(--no-control) ;;
  # 本地手桥需 --enable-hands 确认上电已初始化并授权使能，--workspace-clear 确认双手空载且路径已清空。启动会自动张手，再回位双臂。
  live) flags=(--home-timeout "${ACT_HOME_TIMEOUT:-30}") ;;
  hands-check) flags=(--check-hands) ;;
  check) flags=(--check-dependencies) ;;
  -*) flags=(--dry-run) ;;
  *) echo "Expected dry-run, observe, live, hands-check or check" >&2; exit 2 ;;
esac
if [[ $# -gt 0 && "$mode" != -* ]]; then shift; fi

export DIANA_API_DIR="${DIANA_API_DIR:-$root/DianaApi/bin}"
export PYTHONPATH="$DIANA_API_DIR:$root${PYTHONPATH:+:$PYTHONPATH}"
# 优先使用与当前解释器匹配的 Stereolabs 绑定，避免同名 pyzed.py 遮蔽 pyzed.sl。
python_bin="${PYTHON_BIN:-python3}"
abi="$(env -u LD_PRELOAD "$python_bin" -S -c 'import sys; print("cp%d%d" % sys.version_info[:2])')"
zed_dir="${ZED_PYTHON_DIR:-$HOME/.local/share/act-dexman/zed/$abi}"
if [[ -d "$zed_dir/pyzed" ]]; then
  export PYTHONPATH="$zed_dir:$PYTHONPATH"
fi
# PyTorch can load cuDNN components lazily on the first convolution.
cudnn_dir="$(env -u LD_PRELOAD "$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cudnn/lib")')"
if [[ -f "$cudnn_dir/libcudnn_graph.so.9" ]]; then
  export LD_LIBRARY_PATH="$cudnn_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export LD_LIBRARY_PATH="$DIANA_API_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 训练配置。ft 请同时指定对应的 ACT_CKPT_DIR 和统计文件所在目录。
export ACT_MODEL_TYPE="${ACT_MODEL_TYPE:-auto}"
export ACT_CKPT_DIR="${ACT_CKPT_DIR:-$root/ckpt/peg-in-hole_visual}"
export ACT_CKPT_NAME="${ACT_CKPT_NAME:-policy_best.ckpt}"
export ACT_TASK_NAME="${ACT_TASK_NAME:-real_dexman}"
export ACT_CHUNK_SIZE="${ACT_CHUNK_SIZE:-100}"
export ACT_KL_WEIGHT="${ACT_KL_WEIGHT:-10}"
export ACT_HIDDEN_DIM="${ACT_HIDDEN_DIM:-512}"
export ACT_DIM_FEEDFORWARD="${ACT_DIM_FEEDFORWARD:-3200}"
export ACT_DEVICE="${ACT_DEVICE:-cuda}"

# False 每隔指定步数重新预测。True 每步预测，使用时间聚合。
export ACT_TEMPORAL_AGG="${ACT_TEMPORAL_AGG:-False}"
export ACT_QUERY_FREQUENCY="${ACT_QUERY_FREQUENCY:-40}"
export ACT_TEMPORAL_K="${ACT_TEMPORAL_K:-0.01}"
export ACT_VERBOSE="${ACT_VERBOSE:-True}"

exec env -u LD_PRELOAD "$python_bin" \
  "$root/combined_teleop_portable/bare_hand_combined_policy_pre7d.py" \
  --policy "$root/act_real_act_policy_16d.py" \
  --right-arm-ip 192.168.20.3 --left-arm-ip 192.168.20.2 \
  --right-force-torque-port /dev/right_sri --left-force-torque-port /dev/left_sri \
  --force-torque-baud 230400 --force-torque-timeout 0.5 \
  --rate-hz 30 --camera-timeout 5 \
  --servo-ah-t 0.04 --servo-gain 300 --max-joint-step-rad 0.12 \
  "${flags[@]}" "$@"
