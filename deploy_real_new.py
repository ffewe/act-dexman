#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DEXMAN real-robot deployment for ACT.

Observation expected from DexmanInterface:
{
    "qpos": np.ndarray,        # shape (16,)
    "force": np.ndarray,       # shape (12,)
    "images": {
        "color": np.ndarray,          # (480, 640, 3), RGB, uint8 (RealSense)
    }
}

qpos / action order:
[
    right_arm_joint_1 ... right_arm_joint_7,
    right_hand,
    left_arm_joint_1 ... left_arm_joint_7,
    left_hand
]

action is an ABSOLUTE joint target, because training data uses:
    action[t] = qpos[t+1]
"""

import argparse
import os
import pickle
import signal
import sys
import time

import numpy as np
import torch
from einops import rearrange

from policy import ACTPolicy
from constants import REAL_TASK_CONFIGS

# 真机接口：需要单独实现
from dexman_interface import DexmanInterface


STATE_DIM = 16
FORCE_DIM = 12
TRAIN_IMAGE_HEIGHT = 480
TRAIN_IMAGE_WIDTH = 640
TRAIN_IMAGE_CHANNELS = 3
# Match /opt/Project/Dexman_ROS2_SDK/diana_writing/config/config.yaml.
# The collector receives 1280x720 and stores this exact 640x480 ROI.
COLLECTOR_SOURCE_HEIGHT = 720
COLLECTOR_SOURCE_WIDTH = 1280
COLLECTOR_ROI_X = 534
COLLECTOR_ROI_Y = 239
COLLECTOR_ROI_WIDTH = 640
COLLECTOR_ROI_HEIGHT = 480


# ============================================================
# Policy
# ============================================================

def build_policy(args, camera_names):
    """
    必须和 imitate_episodes.py 训练阶段保持完全一致。
    """

    policy_config = {
        "lr": args.lr,
        "num_queries": args.chunk_size,
        "kl_weight": args.kl_weight,
        "hidden_dim": args.hidden_dim,
        "dim_feedforward": args.dim_feedforward,

        # imitate_episodes.py 当前固定配置
        "lr_backbone": 1e-5,
        "backbone": "resnet18",
        "enc_layers": 4,
        "dec_layers": 7,
        "nheads": 8,

        "camera_names": camera_names,
    }

    policy = ACTPolicy(policy_config)

    ckpt_path = os.path.join(
        args.ckpt_dir,
        args.ckpt_name
    )

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}"
        )

    print(f"[MODEL] Loading checkpoint:")
    print(f"        {ckpt_path}")

    state_dict = torch.load(
        ckpt_path,
        map_location=args.device
    )

    loading_status = policy.load_state_dict(
        state_dict
    )

    print(f"[MODEL] load_state_dict: {loading_status}")

    policy.to(args.device)
    policy.eval()

    return policy


# ============================================================
# Dataset stats
# ============================================================

def load_dataset_stats(ckpt_dir):
    stats_path = os.path.join(
        ckpt_dir,
        "dataset_stats.pkl"
    )

    if not os.path.isfile(stats_path):
        raise FileNotFoundError(
            f"dataset_stats.pkl not found: {stats_path}"
        )

    with open(stats_path, "rb") as f:
        stats = pickle.load(f)

    required_keys = [
        "qpos_mean",
        "qpos_std",
        "action_mean",
        "action_std",
    ]

    for key in required_keys:
        if key not in stats:
            raise KeyError(
                f"{key} not found in dataset_stats.pkl"
            )

    print(f"[STATS] Loaded:")
    print(f"        {stats_path}")

    return stats


# ============================================================
# Preprocess
# ============================================================

def preprocess_qpos(qpos, stats, device):
    """
    与 imitate_episodes.py:
        (qpos - mean) / std
    完全一致。
    """

    qpos = np.asarray(
        qpos,
        dtype=np.float32
    )

    if qpos.shape != (STATE_DIM,):
        raise ValueError(
            f"qpos shape should be ({STATE_DIM},), "
            f"but got {qpos.shape}"
        )

    qpos_norm = (
        qpos - stats["qpos_mean"]
    ) / stats["qpos_std"]

    qpos_tensor = torch.from_numpy(
        qpos_norm
    ).float().to(device)

    qpos_tensor = qpos_tensor.unsqueeze(0)

    return qpos_tensor


def preprocess_force(force, device):
    """
    注意：
    你当前 policy/eval 代码没有对 force 做 dataset stats normalization。
    因此这里也不做归一化。
    """

    force = np.asarray(
        force,
        dtype=np.float32
    )

    if force.shape != (FORCE_DIM,):
        raise ValueError(
            f"force shape should be ({FORCE_DIM},), "
            f"but got {force.shape}"
        )

    force_tensor = torch.from_numpy(
        force
    ).float().to(device)

    force_tensor = force_tensor.unsqueeze(0)

    return force_tensor


def preprocess_camera_image(image, camera_name):
    """Apply the same RealSense ROI preprocessing as diana_writing.

    The collector uses the 1280x720 color stream and crops
    ``[y:y+height, x:x+width]`` with x=534, y=239, width=640,
    height=480.  Accepting an already-cropped frame keeps this function
    compatible with interfaces that perform the crop in their capture thread.
    """
    image = np.asarray(image)
    cropped_shape = (TRAIN_IMAGE_HEIGHT, TRAIN_IMAGE_WIDTH, TRAIN_IMAGE_CHANNELS)
    source_shape = (COLLECTOR_SOURCE_HEIGHT, COLLECTOR_SOURCE_WIDTH, TRAIN_IMAGE_CHANNELS)
    if image.shape == source_shape:
        image = image[
            COLLECTOR_ROI_Y:COLLECTOR_ROI_Y + COLLECTOR_ROI_HEIGHT,
            COLLECTOR_ROI_X:COLLECTOR_ROI_X + COLLECTOR_ROI_WIDTH,
        ]
    if image.shape != cropped_shape:
        raise ValueError(
            f"{camera_name} must be RGB image with shape {cropped_shape} "
            f"after collector ROI, got {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(
            f"{camera_name} must have dtype uint8 like the training data, "
            f"got {image.dtype}")
    return np.ascontiguousarray(image)


def preprocess_images(images, camera_names, device):
    """
    与 imitate_episodes.py 的 get_image() 保持一致：

        H W C
          ↓
        C H W
          ↓
        stack cameras
          ↓
        /255
          ↓
        [1, N_cam, 3, H, W]

    注意：
    policy.py 内部还会进行 ImageNet Normalize，
    所以这里不要再 normalize。
    """

    curr_images = []

    for cam_name in camera_names:

        if cam_name not in images:
            raise KeyError(
                f"Camera {cam_name} missing. "
                f"Available cameras: {list(images.keys())}"
            )

        image = images[cam_name]

        if image is None:
            raise RuntimeError(
                f"{cam_name} image is None"
            )

        image = preprocess_camera_image(image, cam_name)

        # H W C -> C H W
        image = rearrange(
            image,
            "h w c -> c h w"
        )

        curr_images.append(image)

    curr_image = np.stack(
        curr_images,
        axis=0
    )

    curr_image = torch.from_numpy(
        curr_image / 255.0
    ).float().to(device)

    # [N_cam, 3, H, W]
    # ->
    # [1, N_cam, 3, H, W]

    curr_image = curr_image.unsqueeze(0)

    return curr_image


# ============================================================
# Action postprocess
# ============================================================

def postprocess_action(raw_action, stats):
    """
    与 imitate_episodes.py 保持一致：
        action = raw * action_std + action_mean
    """

    action = (
        raw_action * stats["action_std"]
        + stats["action_mean"]
    )

    return action.astype(np.float64)


# ============================================================
# Temporal aggregation
# ============================================================

class TemporalAggregator:
    """
    复现你当前 imitate_episodes.py 中 temporal aggregation：

        k = 0.01
        exp_weights = exp(-k * arange(...))

    每个时间点模型预测 chunk_size 个未来 action。
    当前时刻可能同时收到多个过去 chunk 对当前时刻的预测，
    对这些预测做指数加权融合。
    """

    def __init__(
        self,
        max_timesteps,
        chunk_size,
        state_dim,
        device,
        k=0.01,
    ):
        self.max_timesteps = max_timesteps
        self.chunk_size = chunk_size
        self.state_dim = state_dim
        self.device = device
        self.k = k

        self.all_time_actions = torch.zeros(
            (
                max_timesteps,
                max_timesteps + chunk_size,
                state_dim,
            ),
            dtype=torch.float32,
            device=device,
        )

    def reset(self):
        self.all_time_actions.zero_()

    def update(self, t, all_actions):

        if all_actions.ndim != 3:
            raise ValueError(
                "ACT output must be "
                "[batch, chunk_size, action_dim]"
            )

        if all_actions.shape[0] != 1:
            raise ValueError(
                f"batch should be 1, got "
                f"{all_actions.shape}"
            )

        n = all_actions.shape[1]

        self.all_time_actions[
            t,
            t:t + n
        ] = all_actions[0]

    def get_action(self, t):

        actions_for_curr_step = (
            self.all_time_actions[:, t]
        )

        # 保留你仓库原逻辑：
        # 全维都非0才认为该 action 有效
        populated = torch.all(
            actions_for_curr_step != 0,
            dim=1
        )

        actions_for_curr_step = (
            actions_for_curr_step[populated]
        )

        if len(actions_for_curr_step) == 0:
            raise RuntimeError(
                f"No temporal action available at t={t}"
            )

        exp_weights = np.exp(
            -self.k
            * np.arange(
                len(actions_for_curr_step)
            )
        )

        exp_weights = (
            exp_weights /
            exp_weights.sum()
        )

        exp_weights = torch.from_numpy(
            exp_weights
        ).float().to(self.device)

        exp_weights = exp_weights.unsqueeze(1)

        raw_action = (
            actions_for_curr_step
            * exp_weights
        ).sum(
            dim=0,
            keepdim=True
        )

        return raw_action


# ============================================================
# Safety
# ============================================================

class SafetyFilter:

    def __init__(
        self,
        max_arm_delta,
        max_hand_delta,
        force_limit,
        torque_limit,
    ):
        """
        max_arm_delta:
            每个30Hz周期允许的最大 arm joint 变化量 [rad]

        max_hand_delta:
            手部状态/控制量的最大单步变化

        force_limit:
            单臂三轴合力阈值

        torque_limit:
            单臂三轴合力矩阈值
        """

        self.max_arm_delta = max_arm_delta
        self.max_hand_delta = max_hand_delta
        self.force_limit = force_limit
        self.torque_limit = torque_limit

    def check_force(self, force):

        force = np.asarray(force)

        # 当前约定：
        #
        # right:
        #   Fx Fy Fz Mx My Mz
        #
        # left:
        #   Fx Fy Fz Mx My Mz

        right_force = force[0:3]
        right_torque = force[3:6]

        left_force = force[6:9]
        left_torque = force[9:12]

        right_f_norm = np.linalg.norm(
            right_force
        )

        left_f_norm = np.linalg.norm(
            left_force
        )

        right_t_norm = np.linalg.norm(
            right_torque
        )

        left_t_norm = np.linalg.norm(
            left_torque
        )

        if right_f_norm > self.force_limit:
            raise RuntimeError(
                f"RIGHT force limit exceeded: "
                f"{right_f_norm:.3f} > "
                f"{self.force_limit:.3f}"
            )

        if left_f_norm > self.force_limit:
            raise RuntimeError(
                f"LEFT force limit exceeded: "
                f"{left_f_norm:.3f} > "
                f"{self.force_limit:.3f}"
            )

        if right_t_norm > self.torque_limit:
            raise RuntimeError(
                f"RIGHT torque limit exceeded: "
                f"{right_t_norm:.3f} > "
                f"{self.torque_limit:.3f}"
            )

        if left_t_norm > self.torque_limit:
            raise RuntimeError(
                f"LEFT torque limit exceeded: "
                f"{left_t_norm:.3f} > "
                f"{self.torque_limit:.3f}"
            )

    def limit_step(
        self,
        current_qpos,
        target_qpos,
    ):

        current_qpos = np.asarray(
            current_qpos,
            dtype=np.float64
        )

        target_qpos = np.asarray(
            target_qpos,
            dtype=np.float64
        )

        delta = (
            target_qpos -
            current_qpos
        )

        # right arm 0:7
        delta[0:7] = np.clip(
            delta[0:7],
            -self.max_arm_delta,
            self.max_arm_delta
        )

        # right hand 7
        delta[7] = np.clip(
            delta[7],
            -self.max_hand_delta,
            self.max_hand_delta
        )

        # left arm 8:15
        delta[8:15] = np.clip(
            delta[8:15],
            -self.max_arm_delta,
            self.max_arm_delta
        )

        # left hand 15
        delta[15] = np.clip(
            delta[15],
            -self.max_hand_delta,
            self.max_hand_delta
        )

        safe_target = (
            current_qpos +
            delta
        )

        return safe_target


# ============================================================
# Observation validation
# ============================================================

def validate_observation(
    obs,
    camera_names,
):

    required = [
        "qpos",
        "force",
        "images",
    ]

    for key in required:
        if key not in obs:
            raise KeyError(
                f"Observation missing key: {key}"
            )

    qpos = np.asarray(obs["qpos"])
    force = np.asarray(obs["force"])

    if qpos.shape != (STATE_DIM,):
        raise ValueError(
            f"qpos expected ({STATE_DIM},), "
            f"got {qpos.shape}"
        )

    if force.shape != (FORCE_DIM,):
        raise ValueError(
            f"force expected ({FORCE_DIM},), "
            f"got {force.shape}"
        )

    for cam in camera_names:
        if cam not in obs["images"]:
            raise KeyError(
                f"Missing camera: {cam}"
            )


# ============================================================
# Main deployment
# ============================================================

def deploy(args):

    if args.task_name not in REAL_TASK_CONFIGS:
        raise KeyError(
            f"Unknown real task: {args.task_name}"
        )

    task_config = REAL_TASK_CONFIGS[
        args.task_name
    ]

    camera_names = task_config[
        "camera_names"
    ]

    control_hz = task_config.get(
        "control_hz",
        30
    )

    control_dt = 1.0 / control_hz

    print("=" * 70)
    print("DEXMAN ACT REAL ROBOT DEPLOYMENT")
    print("=" * 70)

    print(f"[CONFIG] task       : {args.task_name}")
    print(f"[CONFIG] cameras    : {camera_names}")
    print(f"[CONFIG] control_hz : {control_hz}")
    print(f"[CONFIG] chunk_size : {args.chunk_size}")
    print(f"[CONFIG] device     : {args.device}")
    print(f"[CONFIG] temporal   : {args.temporal_agg}")
    print(f"[CONFIG] dry_run    : {args.dry_run}")

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    if (
        args.device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA requested but CUDA is not available."
        )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    policy = build_policy(
        args,
        camera_names
    )

    stats = load_dataset_stats(
        args.ckpt_dir
    )

    # --------------------------------------------------------
    # Robot
    # --------------------------------------------------------

    robot = DexmanInterface(
        camera_names=camera_names,
        control_hz=control_hz,
    )

    # --------------------------------------------------------
    # Safety
    # --------------------------------------------------------

    safety = SafetyFilter(
        max_arm_delta=args.max_arm_delta,
        max_hand_delta=args.max_hand_delta,
        force_limit=args.force_limit,
        torque_limit=args.torque_limit,
    )

    # --------------------------------------------------------
    # Temporal aggregation
    # --------------------------------------------------------

    temporal_aggregator = None

    if args.temporal_agg:

        temporal_aggregator = TemporalAggregator(
            max_timesteps=args.max_timesteps,
            chunk_size=args.chunk_size,
            state_dim=STATE_DIM,
            device=args.device,
            k=args.temporal_k,
        )

    # --------------------------------------------------------
    # Shutdown handler
    # --------------------------------------------------------

    running = True

    def stop_handler(sig, frame):
        nonlocal running
        print("\n[STOP] Ctrl+C received.")
        running = False

    signal.signal(
        signal.SIGINT,
        stop_handler
    )

    signal.signal(
        signal.SIGTERM,
        stop_handler
    )

    # --------------------------------------------------------
    # Start hardware
    # --------------------------------------------------------

    print("[ROBOT] Starting hardware...")

    robot.start()

    try:

        # ----------------------------------------------------
        # First observation
        # ----------------------------------------------------

        print("[ROBOT] Waiting for first valid observation...")

        obs = robot.get_observation()

        validate_observation(
            obs,
            camera_names
        )

        print("[ROBOT] Observation ready.")

        print()
        print("Initial qpos:")
        print(
            np.array2string(
                np.asarray(obs["qpos"]),
                precision=4,
                suppress_small=True
            )
        )

        print()
        print("Initial force:")
        print(
            np.array2string(
                np.asarray(obs["force"]),
                precision=4,
                suppress_small=True
            )
        )

        # ----------------------------------------------------
        # Important safety confirmation
        # ----------------------------------------------------

        if args.dry_run:

            print()
            print(
                "[DRY RUN] Robot commands are DISABLED."
            )

        else:

            print()
            print(
                "[WARNING] Robot commands are ENABLED."
            )
            print(
                "[WARNING] Keep emergency stop ready."
            )

        # ----------------------------------------------------
        # Deployment loop
        # ----------------------------------------------------

        t = 0

        while (
            running
            and t < args.max_timesteps
        ):

            loop_start = time.perf_counter()

            # ==================================================
            # 1. Read observation
            # ==================================================

            obs = robot.get_observation()

            validate_observation(
                obs,
                camera_names
            )

            qpos_numpy = np.asarray(
                obs["qpos"],
                dtype=np.float32
            )

            force_numpy = np.asarray(
                obs["force"],
                dtype=np.float32
            )

            images = obs["images"]

            # ==================================================
            # 2. Safety force check BEFORE inference/action
            # ==================================================

            safety.check_force(
                force_numpy
            )

            # ==================================================
            # 3. Preprocess
            # ==================================================

            qpos = preprocess_qpos(
                qpos_numpy,
                stats,
                args.device
            )

            curr_image = preprocess_images(
                images,
                camera_names,
                args.device
            )

            force = preprocess_force(
                force_numpy,
                args.device
            )

            # ==================================================
            # 4. ACT inference
            # ==================================================

            with torch.inference_mode():

                if args.temporal_agg:

                    # temporal aggregation 模式：
                    # 每一帧都重新推理
                    all_actions = policy(
                        qpos,
                        curr_image,
                        force
                    )

                    temporal_aggregator.update(
                        t,
                        all_actions
                    )

                    raw_action = (
                        temporal_aggregator
                        .get_action(t)
                    )

                else:

                    # 最简单闭环方式：
                    # 每一帧重新推理，
                    # 只取 chunk 中第一个 action
                    all_actions = policy(
                        qpos,
                        curr_image,
                        force
                    )

                    raw_action = (
                        all_actions[:, 0]
                    )

            # ==================================================
            # 5. Tensor -> numpy
            # ==================================================

            raw_action = (
                raw_action
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
            )

            if raw_action.shape != (
                STATE_DIM,
            ):
                raise ValueError(
                    f"Policy action shape "
                    f"should be ({STATE_DIM},), "
                    f"got {raw_action.shape}"
                )

            # ==================================================
            # 6. Denormalize action
            # ==================================================

            target_qpos = postprocess_action(
                raw_action,
                stats
            )

            # ==================================================
            # 7. Safety filter
            # ==================================================

            safe_target = safety.limit_step(
                qpos_numpy,
                target_qpos
            )

            # ==================================================
            # 8. Print
            # ==================================================

            if (
                t % args.print_every
                == 0
            ):

                right_force_norm = np.linalg.norm(
                    force_numpy[0:3]
                )

                left_force_norm = np.linalg.norm(
                    force_numpy[6:9]
                )

                print(
                    f"[{t:05d}] "
                    f"R_F={right_force_norm:7.3f} "
                    f"L_F={left_force_norm:7.3f}"
                )

                print(
                    " current:",
                    np.array2string(
                        qpos_numpy,
                        precision=3,
                        suppress_small=True
                    )
                )

                print(
                    " model  :",
                    np.array2string(
                        target_qpos,
                        precision=3,
                        suppress_small=True
                    )
                )

                print(
                    " safe   :",
                    np.array2string(
                        safe_target,
                        precision=3,
                        suppress_small=True
                    )
                )

            # ==================================================
            # 9. Send robot
            # ==================================================

            if not args.dry_run:

                robot.send_action(
                    safe_target
                )

            # ==================================================
            # 10. Maintain control frequency
            # ==================================================

            elapsed = (
                time.perf_counter()
                - loop_start
            )

            sleep_time = (
                control_dt
                - elapsed
            )

            if sleep_time > 0:

                time.sleep(
                    sleep_time
                )

            elif (
                t % args.print_every
                == 0
            ):

                print(
                    f"[WARN] Loop slower than "
                    f"{control_hz} Hz: "
                    f"{elapsed * 1000:.1f} ms"
                )

            t += 1

        print()
        print(
            f"[DONE] Finished at timestep {t}."
        )

    except KeyboardInterrupt:

        print(
            "\n[STOP] KeyboardInterrupt."
        )

    except Exception as exc:

        print()
        print("=" * 70)
        print("[EMERGENCY STOP]")
        print(str(exc))
        print("=" * 70)

        try:
            robot.emergency_stop()
        except Exception as stop_exc:
            print(
                "[WARN] emergency_stop failed:",
                stop_exc
            )

        raise

    finally:

        print("[ROBOT] Stopping robot interface...")

        try:
            robot.stop()
        except Exception as exc:
            print(
                "[WARN] robot.stop() failed:",
                exc
            )

        print("[ROBOT] Shutdown complete.")


# ============================================================
# Args
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Deploy trained ACT policy "
            "on DEXMAN real robot."
        )
    )

    parser.add_argument(
        "--task_name",
        type=str,
        default="real_dexman"
    )

    parser.add_argument(
        "--ckpt_dir",
        type=str,
        required=True
    )

    parser.add_argument(
        "--ckpt_name",
        type=str,
        default="policy_best.ckpt"
    )

    # --------------------------------------------------------
    # 必须与训练命令一致
    # --------------------------------------------------------

    parser.add_argument(
        "--kl_weight",
        type=int,
        default=10
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=100
    )

    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=512
    )

    parser.add_argument(
        "--dim_feedforward",
        type=int,
        default=3200
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5
    )

    # --------------------------------------------------------
    # Deployment
    # --------------------------------------------------------

    parser.add_argument(
        "--device",
        type=str,
        default="cuda"
    )

    parser.add_argument(
        "--max_timesteps",
        type=int,
        default=900
    )

    parser.add_argument(
        "--temporal_agg",
        action="store_true"
    )

    parser.add_argument(
        "--temporal_k",
        type=float,
        default=0.01
    )

    # --------------------------------------------------------
    # Safety
    # --------------------------------------------------------

    parser.add_argument(
        "--max_arm_delta",
        type=float,
        default=0.015,
        help=(
            "Maximum arm joint change "
            "per control cycle [rad]."
        )
    )

    parser.add_argument(
        "--max_hand_delta",
        type=float,
        default=0.10,
        help=(
            "Maximum hand command change "
            "per control cycle."
        )
    )

    parser.add_argument(
        "--force_limit",
        type=float,
        default=40.0,
        help=(
            "Emergency stop threshold "
            "for each arm force norm."
        )
    )

    parser.add_argument(
        "--torque_limit",
        type=float,
        default=8.0,
        help=(
            "Emergency stop threshold "
            "for each arm torque norm."
        )
    )

    # --------------------------------------------------------
    # Debug
    # --------------------------------------------------------

    parser.add_argument(
        "--dry_run",
        action="store_true",
        help=(
            "Run complete inference "
            "without sending robot commands."
        )
    )

    parser.add_argument(
        "--print_every",
        type=int,
        default=10
    )

    return parser.parse_args()


# ============================================================

if __name__ == "__main__":

    args = parse_args()

    deploy(args)
