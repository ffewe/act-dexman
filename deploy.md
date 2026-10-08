# Dexman 真机部署指令

本文档将真机部署明确分为两种情况：

1. **不带力信息的 visual-only 模型部署**；
2. **带力信息的模型部署**。

两种模型不能混用 checkpoint、`ACT_CHUNK_SIZE` 或力传感器参数。

工程目录：

```text
/home/kira/act-dexman
```

训练数据目录：

```text
/Volume/diana_writing
```

当前相机为 RealSense。训练图像输入格式为：

```text
字段：observation["images"]["color"]
格式：RGB、uint8、HWC
尺寸：(480, 640, 3)
模型输入：(B, 1, 3, 480, 640)
预处理：HWC -> CHW -> float32 -> /255
```

采集和部署使用相同的 RealSense 预处理：输入 1280×720 RGB，先裁剪
`x=534, y=239, width=640, height=480`，再得到模型输入 `(480, 640, 3)`。该 ROI
恰好已经是训练尺寸，因此当前不需要额外 resize。

---

## 0. 两种部署方式的区别

### A. 不带力信息的模型

适用于当前的 visual-only 模型，例如：

```text
checkpoint 目录：/home/kira/act-dexman/ckpt/writing_visual
模型文件：detr/models/detr_vae_visual.py
```

启动时必须使用：

```bash
--no-force-torque
```

特点：

- 不打开 `/dev/left_sri` 和 `/dev/right_sri`；
- 不需要传入 `--right-force-torque-port`；
- policy 接口仍保留 force 字段，但由部署程序提供零力输入；
- `detr_vae_visual.py` 中 force 不参与 Transformer、encoder 或 decoder 计算。

### B. 带力信息的模型

适用于使用左右六维力传感器训练的模型，例如旧的：

```text
/home/kira/act-dexman/ckpt-withforce_chunk50
/home/kira/act-dexman/ckpt-withforce_chunk100
```

启动时：

- 不要使用 `--no-force-torque`；
- 必须传入左右力传感器接口；
- 必须保证 checkpoint 与训练时的 force 维度、chunk size 和模型结构一致。

当前 SDK 中力传感器固定接口为：

```text
右侧：/dev/right_sri
左侧：/dev/left_sri
```

策略读取的 12 维力顺序为：

```text
force[0:6]  = 右侧 [Fx, Fy, Fz, Mx, My, Mz]
force[6:12] = 左侧 [Fx, Fy, Fz, Mx, My, Mz]
```

---

## 1. 通用环境准备

每个新终端执行：

```bash
conda activate aloha5090
cd /home/kira/act-dexman

# act_real_policy.py 需要导入项目根目录下的 policy.py
export DIANA_API_DIR=/home/kira/act-dexman/combined_teleop_portable/bin
export PYTHONPATH=$DIANA_API_DIR:/home/kira/act-dexman:${PYTHONPATH}
export LD_LIBRARY_PATH=$DIANA_API_DIR:/opt/Project/Dexman_ROS2_SDK/install/diana_api/lib:${LD_LIBRARY_PATH}
```

检查 Python 模块路径：

```bash
python -c "import policy; print(policy.__file__)"
```

应输出类似：

```text
/home/kira/act-dexman/policy.py
```

加载 ROS 2 / Dexman SDK 环境：

```bash
source /opt/ros/jazzy/setup.zsh
source /opt/Project/Dexman_ROS2_SDK/install/setup.zsh
```

检查依赖：

```bash
python - <<'PY'
import torch
import serial
import pyrealsense2
import DianaApi

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("pyserial: OK")
print("pyrealsense2: OK")
print("DianaApi: OK")
PY
```

查看 RealSense：

```bash
rs-enumerate-devices
```

如果有多个 RealSense，相机序列号可以通过下面的参数指定：

```bash
--realsense-serial <RealSense序列号>
```

查看双手接口：

```bash
ls -l /dev/left_hand /dev/right_hand 2>/dev/null || true
ls -l /dev/serial/by-id/ 2>/dev/null || true
```

如果实际设备名不是 `/dev/left_hand` 和 `/dev/right_hand`，需要替换后续命令中的路径。

---

# A. 不带力信息的模型部署

## A.1 使用的模型配置

```bash
export ACT_CKPT_DIR=/home/kira/act-dexman/ckpt/writing_visual
export ACT_CKPT_NAME=policy_best.ckpt
export ACT_TASK_NAME=real_dexman
export ACT_CHUNK_SIZE=100
export ACT_KL_WEIGHT=10
export ACT_HIDDEN_DIM=512
export ACT_DIM_FEEDFORWARD=3200
export ACT_DEVICE=cuda
export ACT_TEMPORAL_AGG=true
export ACT_TEMPORAL_K=0.01
```

如果没有 NVIDIA GPU，将：

```bash
export ACT_DEVICE=cuda
```

改成：

```bash
export ACT_DEVICE=cpu
```

检查 checkpoint：

```bash
test -f "$ACT_CKPT_DIR/$ACT_CKPT_NAME" && echo "checkpoint OK"
test -f "$ACT_CKPT_DIR/dataset_stats.pkl" && echo "dataset stats OK"
```

## A.2 不连接硬件的 dry-run

这个命令只加载模型并执行一次测试推理，不连接 RealSense、机器人、双手或力传感器：

```bash
cd /home/kira/act-dexman
export DIANA_API_DIR=/home/kira/act-dexman/combined_teleop_portable/bin
export PYTHONPATH=$DIANA_API_DIR:/home/kira/act-dexman:${PYTHONPATH}
export LD_LIBRARY_PATH=$DIANA_API_DIR:/opt/Project/Dexman_ROS2_SDK/install/diana_api/lib:${LD_LIBRARY_PATH}

env -u LD_PRELOAD \
  ACT_CKPT_DIR="$ACT_CKPT_DIR" \
  ACT_CKPT_NAME="$ACT_CKPT_NAME" \
  ACT_TASK_NAME="$ACT_TASK_NAME" \
  ACT_CHUNK_SIZE="$ACT_CHUNK_SIZE" \
  ACT_KL_WEIGHT="$ACT_KL_WEIGHT" \
  ACT_HIDDEN_DIM="$ACT_HIDDEN_DIM" \
  ACT_DIM_FEEDFORWARD="$ACT_DIM_FEEDFORWARD" \
  ACT_DEVICE="$ACT_DEVICE" \
  ACT_TEMPORAL_AGG="$ACT_TEMPORAL_AGG" \
  ACT_TEMPORAL_K="$ACT_TEMPORAL_K" \
  python combined_teleop_portable/bare_hand_combined_policy.py \
      --policy /home/kira/act-dexman/act_real_policy.py \
      --dry-run
```

注意：`dry-run` 不需要 `--no-force-torque`，因为程序在 dry-run 路径中不会启动硬件；真正连接硬件时必须添加 `--no-force-torque`。

## A.3 只读真机测试

`--no-control` 会读取相机、机器人和双手反馈并执行推理，但不会发送控制动作。

```bash
cd /home/kira/act-dexman

# 如果前面没有设置，则重新设置
export DIANA_API_DIR=/home/kira/act-dexman/combined_teleop_portable/bin
export PYTHONPATH=$DIANA_API_DIR:/home/kira/act-dexman:${PYTHONPATH}
export LD_LIBRARY_PATH=$DIANA_API_DIR:/opt/Project/Dexman_ROS2_SDK/install/diana_api/lib:${LD_LIBRARY_PATH}
export ACT_CKPT_DIR=/home/kira/act-dexman/ckpt/writing_visual
export ACT_CKPT_NAME=policy_best.ckpt
export ACT_TASK_NAME=real_dexman
export ACT_CHUNK_SIZE=100
export ACT_KL_WEIGHT=10
export ACT_HIDDEN_DIM=512
export ACT_DIM_FEEDFORWARD=3200
export ACT_DEVICE=cuda
export ACT_TEMPORAL_AGG=true
export ACT_TEMPORAL_K=0.01

env -u LD_PRELOAD \
  ACT_CKPT_DIR="$ACT_CKPT_DIR" \
  ACT_CKPT_NAME="$ACT_CKPT_NAME" \
  ACT_TASK_NAME="$ACT_TASK_NAME" \
  ACT_CHUNK_SIZE="$ACT_CHUNK_SIZE" \
  ACT_KL_WEIGHT="$ACT_KL_WEIGHT" \
  ACT_HIDDEN_DIM="$ACT_HIDDEN_DIM" \
  ACT_DIM_FEEDFORWARD="$ACT_DIM_FEEDFORWARD" \
  ACT_DEVICE="$ACT_DEVICE" \
  ACT_TEMPORAL_AGG="$ACT_TEMPORAL_AGG" \
  ACT_TEMPORAL_K="$ACT_TEMPORAL_K" \
  python combined_teleop_portable/bare_hand_combined_policy.py \
      --policy /home/kira/act-dexman/act_real_policy.py \
      --right-arm-ip 192.168.20.3 \
      --left-arm-ip 192.168.20.2 \
      --right-hand-port /dev/right_hand \
      --left-hand-port /dev/left_hand \
      --hand-baud 115200 \
      --rate-hz 30 \
      --camera-timeout 5 \
      --camera-scale 1.0 \
      --no-force-torque \
      --no-control
```

如需指定 RealSense：

```bash
      --realsense-serial <RealSense序列号> \
```

把它放在 `--camera-timeout 5` 后面即可。

## A.4 正式真机控制

确认 A.3 运行正常后，按 `Ctrl-C` 停止只读测试，确认机器人处于安全姿态，然后执行正式控制命令。

正式控制命令与 A.3 相同，但去掉：

```bash
--no-control
```

也就是保留：

```bash
--no-force-torque
```

正式启动命令：

```bash
cd /home/kira/act-dexman
export DIANA_API_DIR=/home/kira/act-dexman/combined_teleop_portable/bin
export PYTHONPATH=$DIANA_API_DIR:/home/kira/act-dexman:${PYTHONPATH}
export LD_LIBRARY_PATH=$DIANA_API_DIR:/opt/Project/Dexman_ROS2_SDK/install/diana_api/lib:${LD_LIBRARY_PATH}

export ACT_CKPT_DIR=/home/kira/act-dexman/ckpt/writing_visual
export ACT_CKPT_NAME=policy_best.ckpt
export ACT_TASK_NAME=real_dexman
export ACT_CHUNK_SIZE=100
export ACT_KL_WEIGHT=10
export ACT_HIDDEN_DIM=512
export ACT_DIM_FEEDFORWARD=3200
export ACT_DEVICE=cuda
export ACT_TEMPORAL_AGG=true
export ACT_TEMPORAL_K=0.01

env -u LD_PRELOAD \
  ACT_CKPT_DIR="$ACT_CKPT_DIR" \
  ACT_CKPT_NAME="$ACT_CKPT_NAME" \
  ACT_TASK_NAME="$ACT_TASK_NAME" \
  ACT_CHUNK_SIZE="$ACT_CHUNK_SIZE" \
  ACT_KL_WEIGHT="$ACT_KL_WEIGHT" \
  ACT_HIDDEN_DIM="$ACT_HIDDEN_DIM" \
  ACT_DIM_FEEDFORWARD="$ACT_DIM_FEEDFORWARD" \
  ACT_DEVICE="$ACT_DEVICE" \
  ACT_TEMPORAL_AGG="$ACT_TEMPORAL_AGG" \
  ACT_TEMPORAL_K="$ACT_TEMPORAL_K" \
  python combined_teleop_portable/bare_hand_combined_policy.py \
      --policy /home/kira/act-dexman/act_real_policy.py \
      --right-arm-ip 192.168.20.3 \
      --left-arm-ip 192.168.20.2 \
      --right-hand-port /dev/right_hand \
      --left-hand-port /dev/left_hand \
      --hand-baud 115200 \
      --rate-hz 30 \
      --camera-timeout 5 \
      --camera-scale 1.0 \
      --no-force-torque \
      --servo-ah-t 0.04 \
      --servo-gain 300 \
      --max-joint-step-rad 0.12
```

---

# B. 带力信息的模型部署

## B.1 使用的模型配置

下面以旧的带力模型为例。必须根据实际 checkpoint 修改目录和 chunk size：

```bash
# chunk50 模型
export ACT_CKPT_DIR=/home/kira/act-dexman/ckpt-withforce_chunk50
export ACT_CHUNK_SIZE=50

# 如果实际使用 chunk100 模型，则改成：
# export ACT_CKPT_DIR=/home/kira/act-dexman/ckpt-withforce_chunk100
# export ACT_CHUNK_SIZE=100

export ACT_CKPT_NAME=policy_best.ckpt
export ACT_TASK_NAME=real_dexman
export ACT_KL_WEIGHT=10
export ACT_HIDDEN_DIM=512
export ACT_DIM_FEEDFORWARD=3200
export ACT_DEVICE=cuda
export ACT_TEMPORAL_AGG=true
export ACT_TEMPORAL_K=0.01
```

检查 checkpoint：

```bash
test -f "$ACT_CKPT_DIR/$ACT_CKPT_NAME" && echo "checkpoint OK"
test -f "$ACT_CKPT_DIR/dataset_stats.pkl" && echo "dataset stats OK"
```

## B.2 带力模型的力传感器准备

SDK 中的力传感器接口为：

```text
右侧：/dev/right_sri
左侧：/dev/left_sri
```

检查：

```bash
ls -l /dev/right_sri /dev/left_sri
readlink -f /dev/right_sri
readlink -f /dev/left_sri
fuser -v /dev/right_sri /dev/left_sri 2>/dev/null || true
```

不要同时启动 SDK 的 `sri_ftsensor` ROS 节点和 ACT 策略，因为两者会同时占用力传感器串口。

检查当前用户串口权限：

```bash
groups
```

如果没有 `dialout`：

```bash
sudo usermod -aG dialout "$USER"
```

重新登录后生效。

## B.3 带力模型只读真机测试

带力模型不使用 `--no-force-torque`，必须传入两个力传感器端口：

```bash
cd /home/kira/act-dexman
export DIANA_API_DIR=/home/kira/act-dexman/combined_teleop_portable/bin
export PYTHONPATH=$DIANA_API_DIR:/home/kira/act-dexman:${PYTHONPATH}
export LD_LIBRARY_PATH=$DIANA_API_DIR:/opt/Project/Dexman_ROS2_SDK/install/diana_api/lib:${LD_LIBRARY_PATH}

export ACT_CKPT_DIR=/home/kira/act-dexman/ckpt-withforce_chunk50
export ACT_CKPT_NAME=policy_best.ckpt
export ACT_TASK_NAME=real_dexman
export ACT_CHUNK_SIZE=50
export ACT_KL_WEIGHT=10
export ACT_HIDDEN_DIM=512
export ACT_DIM_FEEDFORWARD=3200
export ACT_DEVICE=cuda
export ACT_TEMPORAL_AGG=true
export ACT_TEMPORAL_K=0.01

env -u LD_PRELOAD \
  ACT_CKPT_DIR="$ACT_CKPT_DIR" \
  ACT_CKPT_NAME="$ACT_CKPT_NAME" \
  ACT_TASK_NAME="$ACT_TASK_NAME" \
  ACT_CHUNK_SIZE="$ACT_CHUNK_SIZE" \
  ACT_KL_WEIGHT="$ACT_KL_WEIGHT" \
  ACT_HIDDEN_DIM="$ACT_HIDDEN_DIM" \
  ACT_DIM_FEEDFORWARD="$ACT_DIM_FEEDFORWARD" \
  ACT_DEVICE="$ACT_DEVICE" \
  ACT_TEMPORAL_AGG="$ACT_TEMPORAL_AGG" \
  ACT_TEMPORAL_K="$ACT_TEMPORAL_K" \
  python combined_teleop_portable/bare_hand_combined_policy.py \
      --policy /home/kira/act-dexman/act_real_policy.py \
      --right-arm-ip 192.168.20.3 \
      --left-arm-ip 192.168.20.2 \
      --right-hand-port /dev/right_hand \
      --left-hand-port /dev/left_hand \
      --right-force-torque-port /dev/right_sri \
      --left-force-torque-port /dev/left_sri \
      --force-torque-baud 230400 \
      --hand-baud 115200 \
      --rate-hz 30 \
      --camera-timeout 5 \
      --camera-scale 1.0 \
      --no-control
```

确认：

- 两侧力传感器均有有效帧；
- 力传感器基线成功采集；
- RealSense 图像为 RGB `(480, 640, 3)`；
- checkpoint 没有 shape mismatch；
- `--no-control` 下机器人不会执行策略动作。

## B.4 带力模型正式真机控制

确认 B.3 正常后，按 `Ctrl-C` 停止只读进程。确认安全后执行正式控制命令。

正式命令与 B.3 相同，但去掉：

```bash
--no-control
```

完整命令：

```bash
cd /home/kira/act-dexman
export DIANA_API_DIR=/home/kira/act-dexman/combined_teleop_portable/bin
export PYTHONPATH=$DIANA_API_DIR:/home/kira/act-dexman:${PYTHONPATH}
export LD_LIBRARY_PATH=$DIANA_API_DIR:/opt/Project/Dexman_ROS2_SDK/install/diana_api/lib:${LD_LIBRARY_PATH}

export ACT_CKPT_DIR=/home/kira/act-dexman/ckpt-withforce_chunk50
export ACT_CKPT_NAME=policy_best.ckpt
export ACT_TASK_NAME=real_dexman
export ACT_CHUNK_SIZE=50
export ACT_KL_WEIGHT=10
export ACT_HIDDEN_DIM=512
export ACT_DIM_FEEDFORWARD=3200
export ACT_DEVICE=cuda
export ACT_TEMPORAL_AGG=true
export ACT_TEMPORAL_K=0.01

env -u LD_PRELOAD \
  ACT_CKPT_DIR="$ACT_CKPT_DIR" \
  ACT_CKPT_NAME="$ACT_CKPT_NAME" \
  ACT_TASK_NAME="$ACT_TASK_NAME" \
  ACT_CHUNK_SIZE="$ACT_CHUNK_SIZE" \
  ACT_KL_WEIGHT="$ACT_KL_WEIGHT" \
  ACT_HIDDEN_DIM="$ACT_HIDDEN_DIM" \
  ACT_DIM_FEEDFORWARD="$ACT_DIM_FEEDFORWARD" \
  ACT_DEVICE="$ACT_DEVICE" \
  ACT_TEMPORAL_AGG="$ACT_TEMPORAL_AGG" \
  ACT_TEMPORAL_K="$ACT_TEMPORAL_K" \
  python combined_teleop_portable/bare_hand_combined_policy.py \
      --policy /home/kira/act-dexman/act_real_policy.py \
      --right-arm-ip 192.168.20.3 \
      --left-arm-ip 192.168.20.2 \
      --right-hand-port /dev/right_hand \
      --left-hand-port /dev/left_hand \
      --right-force-torque-port /dev/right_sri \
      --left-force-torque-port /dev/left_sri \
      --force-torque-baud 230400 \
      --hand-baud 115200 \
      --rate-hz 30 \
      --camera-timeout 5 \
      --camera-scale 1.0 \
      --servo-ah-t 0.04 \
      --servo-gain 300 \
      --max-joint-step-rad 0.12
```

---

## 12. 两种部署的关键对照表

| 项目 | 不带力模型 | 带力模型 |
|---|---|---|
| checkpoint 示例 | `ckpt/writing_visual` | `ckpt-withforce_chunk50` 或 `ckpt-withforce_chunk100` |
| 模型 | `detr_vae_visual.py` | 带 force 输入的模型 |
| `ACT_CHUNK_SIZE` | 100 | 必须按训练配置，示例为 50 |
| `--no-force-torque` | 必须添加 | 不能添加 |
| 右力传感器参数 | 不传 | `/dev/right_sri` |
| 左力传感器参数 | 不传 | `/dev/left_sri` |
| 力传感器串口 | 不打开 | 230400、8E1 |
| 相机 | RealSense color | RealSense color |
| 图像 | RGB uint8 `(480,640,3)` | RGB uint8 `(480,640,3)` |

---

## 13. 停止和紧急处理

正常停止：

```text
Ctrl-C
```

如果机器人出现异常运动、通信失控或动作超出预期：

1. 立即按硬件急停；
2. 再按 `Ctrl-C` 结束程序；
3. 确认机器人停止后再排查输入和 checkpoint；
4. 未确认安全前不要重新启动正式控制。

不要把 `kill -9` 作为正常停止方式。只有进程无法响应且机器人已经由硬件急停保护时，才考虑强制结束进程。

---

## 14. RealSense 报 `Device or resource busy`

如果出现：

```text
xioctl(VIDIOC_S_FMT) failed, errno=16 Last Error: Device or resource busy
```

说明 RealSense 的 `/dev/video*` 正被其他程序占用。当前 ACT 部署程序需要直接打开相机，因此不要同时运行 SDK 的 RealSense ROS 节点。

检查占用进程：

```bash
fuser -v /dev/video* 2>/dev/null || true
lsof /dev/video* 2>/dev/null || true
ps -eo pid,ppid,user,etime,cmd | grep -Ei 'realsense|realsense2_camera|writing_data_collector|camera' | grep -v grep
```

如果看到类似：

```text
ros2 launch dexman_control start.launch.py
realsense2_camera_node
```

请回到启动该 ROS launch 的终端，按：

```text
Ctrl-C
```

停止整个 SDK bringup，然后确认相机已经释放：

```bash
fuser -v /dev/video* 2>/dev/null || true
```

如果没有进程输出，再启动 ACT 策略。不要只停止父进程后立即重启策略，也不要同时运行：

```text
ros2 launch dexman_control start.launch.py
ACT bare_hand_combined_policy.py
```

因为两者都会访问 RealSense；SDK bringup 还可能占用机器人和双手接口。

## C. writing_visual 右手任务部署约束

当前 `/home/kira/act-dexman/ckpt/writing_visual/policy_best.ckpt` 对应的部署脚本已经按采集方式设置为“右侧任务、左侧固定”：

- **左臂**只建立反馈连接，不释放刹车、不移动到 `initial_arm_joints.json`，也不发送 `servoJ`；因此保持启动时的位姿。
- **左手**只读取反馈，不发送打开、闭合、力控停止或角度复位命令；因此保持启动时的姿态。
- **右臂**启动时移动到 `initial_arm_joints.json` 中的右臂初始位姿，随后只由模型输出控制。
- **右手**启动时进入闭合/native force grasp 状态，并忽略模型输出的手部开关量，整个部署期间保持闭合。部署中的“闭合”沿用采集/手控代码的二值语义 `False/0.0`，并通过已有 native force grasp 配置实现；数据文件中也存在连续手部值（例如 `37.8`），因此不直接把模型输出的连续手部数值发送给右手。
- 模型仍然接收左右侧反馈作为观测，但只有右臂动作会发送到真机。

修改前的原始部署脚本备份为：

```text
combined_teleop_portable/bare_hand_combined_policy_old.py
```

首次上机建议仍然先使用 `--no-control` 检查相机、双手反馈、DianaApi 和模型加载；正式控制时去掉 `--no-control`，并确保急停可用。

---

# 15. 最终版：旧 16D ACT 模型右臂-only 真机部署

> 本节是当前最终部署版本，优先级高于前面使用旧部署脚本的示例。
> 使用的部署文件为：
>
> ```text
> combined_teleop_portable/bare_hand_combined_policy_right_only_16d.py
> ```

## 15.1 动作屏蔽规则

旧模型仍使用完整输入/输出维度：

```text
qpos   = 16 维
force  = 12 维
action = 16 维
```

但是发送到真实机器人的动作严格屏蔽为：

```text
右臂：model_action[0:7]
右手：启动时闭合，之后固定闭合，忽略 model_action[7]
左臂：读取部署启动时的实际关节角，并持续保持该姿态
左手：只读取启动时姿态，不发送任何动作
```

不会把旧模型的以下输出发送到机器人：

```text
model_action[7]
model_action[8:15]
model_action[15]
```

代码不会把机器人移动到预设的 `initial_arm_joints.json` 姿态。左臂的保持姿态就是程序启动时从真实机器人反馈读取到的当前姿态。

右手闭合参数沿用采集端 `/opt/Project/Dexman_ROS2_SDK` 和 `connect2.py` 的配置：

```text
initial_angles = (75, 25, 25, 25, 25, 25)
maximum_angles = (75, 43, 43, 43, 43, 43)
thresholds      = (150, 150, 150, 150, 150)
speeds          = (200, 200, 200, 200, 200, 200)
```

## 15.2 环境准备

当前机器的 `LD_PRELOAD` 可能被 NoMachine 设置为 `/usr/NX/lib/libnxegl.so`，这会与 PyTorch/cuDNN 冲突并导致：

```text
Unable to load ... libcudnn_graph.so
Invalid handle. Cannot load symbol cudnnCreate
IOT instruction
```

在启动 ACT 前先执行：

```bash
unset LD_PRELOAD
```

或者直接使用本节后面命令中的 `env -u LD_PRELOAD`。不要在清除该变量前启动正式真机控制。

```bash
conda activate aloha5090
cd /home/kira/act-dexman

export DIANA_API_DIR=/home/kira/act-dexman/combined_teleop_portable/bin
export PYTHONPATH=$DIANA_API_DIR:/home/kira/act-dexman:${PYTHONPATH}
export LD_LIBRARY_PATH=$DIANA_API_DIR:/opt/Project/Dexman_ROS2_SDK/install/diana_api/lib:${LD_LIBRARY_PATH}

source /opt/ros/jazzy/setup.zsh
source /opt/Project/Dexman_ROS2_SDK/install/setup.zsh
```

确认力传感器设备存在：

```bash
ls -l /dev/right_sri /dev/left_sri
```

确认双手设备路径。如果实际路径不同，请替换部署命令中的 `--right-hand-port` 和 `--left-hand-port`：

```bash
ls -l /dev/right_hand /dev/left_hand
```

## 15.3 旧 16D 带力模型正式部署命令

下面命令以旧 checkpoint：

```text
/home/kira/act-dexman/ckpt-withforce_chunk100
```

为例：

```bash
cd /home/kira/act-dexman

ACT_CKPT_DIR=/home/kira/act-dexman/ckpt-withforce_chunk100 \
ACT_CKPT_NAME=policy_best.ckpt \
ACT_TASK_NAME=real_dexman \
ACT_CHUNK_SIZE=100 \
ACT_KL_WEIGHT=10 \
ACT_HIDDEN_DIM=512 \
ACT_DIM_FEEDFORWARD=3200 \
ACT_DEVICE=cuda \
ACT_TEMPORAL_AGG=true \
ACT_TEMPORAL_K=0.01 \
python3 combined_teleop_portable/bare_hand_combined_policy_right_only_16d.py \
    --policy ./act_real_policy_pre7d.py \
    --right-arm-ip 192.168.20.3 \
    --left-arm-ip 192.168.20.2 \
    --right-hand-port /dev/right_hand \
    --left-hand-port /dev/left_hand \
    --right-force-torque-port /dev/right_sri \
    --left-force-torque-port /dev/left_sri \
    --force-torque-baud 230400 \
    --hand-baud 115200 \
    --rate-hz 30 \
    --camera-timeout 5 \
    --camera-scale 1.0 \
    --servo-ah-t 0.04 \
    --servo-gain 300 \
    --max-joint-step-rad 0.12
```

如果不想修改当前 shell 的环境变量，也可以把最后一行改成：

```bash
env -u LD_PRELOAD python3 combined_teleop_portable/bare_hand_combined_policy_right_only_16d.py \
    --policy ./act_real_policy_pre7d.py \
    --right-arm-ip 192.168.20.3 \
    --left-arm-ip 192.168.20.2 \
    --right-hand-port /dev/right_hand \
    --left-hand-port /dev/left_hand \
    --right-force-torque-port /dev/right_sri \
    --left-force-torque-port /dev/left_sri \
    --force-torque-baud 230400 \
    --hand-baud 115200 \
    --rate-hz 30 \
    --camera-timeout 5 \
    --camera-scale 1.0 \
    --servo-ah-t 0.04 \
    --servo-gain 300 \
    --max-joint-step-rad 0.12
```

注意：每一行末尾的反斜杠 `\\` 后面不能有空格。

如果实际右手/左手设备不是 `/dev/right_hand` 和 `/dev/left_hand`，只替换这两个参数；力传感器设备仍然使用：

```text
右侧：/dev/right_sri
左侧：/dev/left_sri
```

## 15.4 上机前 dry-run

dry-run 只加载 checkpoint，不连接相机、力传感器、双手和机械臂：

```bash
cd /home/kira/act-dexman

ACT_CKPT_DIR=/home/kira/act-dexman/ckpt-withforce_chunk100 \
ACT_CKPT_NAME=policy_best.ckpt \
ACT_DEVICE=cpu \
python3 combined_teleop_portable/bare_hand_combined_policy_right_only_16d.py \
    --policy ./act_real_policy_pre7d.py \
    --dry-run
```

应看到类似：

```text
qpos/action dim : 16
force dim       : 12
load_state_dict: <All keys matched successfully>
```

## 15.5 更换其他旧 16D checkpoint

只需要修改 `ACT_CKPT_DIR`，例如：

```bash
ACT_CKPT_DIR=/home/kira/act-dexman/ckpt-withforce_chunk50
```

同时把：

```bash
ACT_CHUNK_SIZE=50
```

并确保该目录中存在：

```text
policy_best.ckpt
dataset_stats.pkl
```

## 15.6 重要说明

当前旧 16D 模型推理时仍然接收完整的 16 维 `qpos` 和 12 维 `force`，这是为了匹配旧 checkpoint 的网络结构；但左臂、左手和右手的模型输出均在部署端被丢弃，不会发送给真机。只有右臂的 `action[0:7]` 会作为模型动作发送。

如果启动后出现：

```text
both --right-force-torque-port and --left-force-torque-port are required
```

说明命令没有传入力传感器端口。必须补上：

```bash
--right-force-torque-port /dev/right_sri \
--left-force-torque-port /dev/left_sri
```

## 15.4 右手 native force 初始化失败时的处理

如果启动时出现：

```text
[Hands] right force-control motion did not report idle before reset
[Run] Policy deployment failed: right hand rejected native force parameters
```

通常表示上一次进程异常退出后，右手仍处于 native force-control 状态。当前部署脚本已经在发送 `0x40` 参数前执行以下恢复流程：

1. 重复发送退出 native force 的 `0x4A/0`；
2. 最多等待 10 秒，直到 `0x4B` 查询到 6 个电机全部 idle；
3. 发送采集端同样的右手初始闭合姿态 `(75,25,25,25,25,25)`；
4. 重试 native force 参数配置，成功后再启动闭合力控。

如果仍然失败，不要连续反复启动正式部署程序。先停止当前程序，并对右手执行一次物理重启/重新上电（或按设备规定的 reset），确认右手不再运动后，再重新运行上面的命令。左手在本部署模式下不会发送 force-control 停止或复位命令。

## 15.5 右手改为纯位置控制及状态切换工具

真机部署中的右手现在使用**纯位置控制**，不再发送 native force-control 的参数帧 `0x40`，也不再发送启动力控命令 `0x4A/1`。右手只重复发送采集时的固定闭合角度：

```text
(75, 25, 25, 25, 25, 25)
```

如果右手之前由旧版本部署程序启动过 native force-control，先运行一次恢复工具：

```bash
cd /home/kira/act-dexman
python3 combined_teleop_portable/switch_right_hand_position_mode.py \
    --port /dev/right_hand \
    --baud 115200 \
    --timeout 15 \
    --angles 75 25 25 25 25 25
```

该工具只执行：

```text
0x4A/0：退出 native force-control
0x4B：查询当前状态
0x10：发送固定位置闭合角度
```

它不会发送 `0x40`，不会启动力控，也不会控制左手。若工具多次发送 `0x4A/0` 后仍不能恢复，说明右手控制板需要物理重新上电或硬件 reset。

## 15.6 临时跳过手部，仅部署旧 checkpoint 的机械臂动作

如果当前只需要验证旧 checkpoint 对右臂的控制，可以使用 `--skip-hands`：

```bash
cd /home/kira/act-dexman

env -u LD_PRELOAD \
python3 combined_teleop_portable/bare_hand_combined_policy_right_only_16d.py \
    --skip-hands \
    --policy ./act_real_policy_pre7d.py \
    --right-arm-ip 192.168.20.3 \
    --left-arm-ip 192.168.20.2 \
    --right-force-torque-port /dev/right_sri \
    --left-force-torque-port /dev/left_sri \
    --force-torque-baud 230400 \
    --rate-hz 30 \
    --camera-timeout 5 \
    --camera-scale 1.0 \
    --servo-ah-t 0.04 \
    --servo-gain 300 \
    --max-joint-step-rad 0.12
```

`--skip-hands` 模式下：

- 不打开 `/dev/right_hand` 或 `/dev/left_hand`；
- 不检查手部是否连接；
- 不读取手部角度和触觉；
- 不发送任何手部命令，也不会发送 `0x40`、`0x4A` 或 `0x10` 手部协议帧；
- 为兼容旧 16D checkpoint，观测中使用固定手部占位值，右手 25 度、左手 15 度，触觉置零；
- 机械臂动作保持：右臂使用模型 `action[0:7]`，左臂保持启动时读取的关节姿态。

因此这个模式仍然保留旧模型需要的 `qpos=16`、`force=12` 和触觉数组形状，但真机只控制机械臂。
