# 右臂单臂 ACT 训练命令

```bash
python3 imitate_episodes.py \
    --task_name real_dexman \
    --ckpt_dir /home/kira/act-dexman/ckpt/right_arm_only_ft \
    --policy_class ACT \
    --kl_weight 10 \
    --chunk_size 100 \
    --hidden_dim 512 \
    --batch_size 8 \
    --dim_feedforward 3200 \
    --num_epochs 20000 \
    --lr 1e-5 \
    --seed 0
```

训练数据配置：

- 数据目录：`/Volume/diana_writing`
- `qpos`：右臂 7 维
- `force`：右腕 6 维力/力矩
- `action`：右臂 7 维
- 左臂、右手、左手不参与数值数据训练

注意：每个续行反斜杠 `\` 后面必须立即换行，不能添加空格或其他字符。

# 旧 16D ACT 模型：右臂-only 真机部署

```bash
cd /home/kira/act-dexman

ACT_CKPT_DIR=/home/kira/act-dexman/ckpt-withforce_chunk100 \
ACT_CKPT_NAME=policy_best.ckpt \
ACT_DEVICE=cuda \
python3 combined_teleop_portable/bare_hand_combined_policy_right_only_16d.py \
    --policy ./act_real_policy_pre7d.py
```

部署动作屏蔽规则：

- 右臂：只发送模型 `action[0:7]`
- 右手：启动时按采集端参数闭合 `(75, 25, 25, 25, 25, 25)`，之后忽略模型手部输出
- 左臂：读取部署启动时的实际关节角，并持续保持该姿态
- 左手：只读取反馈，不发送打开/闭合/复位命令，保持启动时姿态
- 图像：RealSense 采集 `1280x720 RGB`，部署使用与采集一致的 ROI：`x=534, y=239, width=640, height=480`，最终输入 `(480, 640, 3)` RGB

真机运行前可先执行不连接硬件的检查：

```bash
ACT_CKPT_DIR=/home/kira/act-dexman/ckpt-withforce_chunk100 \
ACT_DEVICE=cpu \
python3 combined_teleop_portable/bare_hand_combined_policy_right_only_16d.py \
    --policy ./act_real_policy_pre7d.py \
    --dry-run
```
