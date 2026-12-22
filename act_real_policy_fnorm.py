#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
act_real_policy.py

ACT policy adapter for bare_hand_combined_policy.py.

Runtime flow:

    bare_hand_combined_policy.py
            |
            | load_policy()
            v
        ACTRealPolicy
            |
            | predict(observation)
            v
       ACT inference
            |
            v
       action16
            |
            +-- right arm 7 joints
            +-- right hand 0/1
            +-- left arm 7 joints
            +-- left hand 0/1


Observation format expected from bare_hand_combined_policy.py:

{
    "qpos": np.ndarray,       # (16,)
    "force": np.ndarray,      # (6,) or (12,), raw right wrist first
    "images": {
        "color": np.ndarray,  # RGB uint8 HxWx3, training camera input
    },
    ...
}


qpos/action order:

    [0:7]    right arm joints
    [7]      right hand: 1=open, 0=closed
    [8:15]   left arm joints
    [15]     left hand: 1=open, 0=closed


IMPORTANT
---------

1. Supply raw wrist measurements, right arm first. Do not subtract a baseline.
2. Force uses six per-channel training statistics from dataset_stats.pkl.
3. qpos and action DO use dataset_stats.pkl normalization.

4. Hand targets in the training dataset are discrete {0, 1}, while ACT
   performs continuous regression. Therefore the denormalized ACT hand
   output is converted back to stable {0, 1} using hysteresis.

5. Arm joint safety / limits / max joint step / servoJ are handled by
   bare_hand_combined_policy.py, NOT here.
"""

import os
import pickle
import sys
from contextlib import contextmanager
from typing import Dict, Optional

import numpy as np
import torch

from policy import ACTPolicy

try:
    from constants import REAL_TASK_CONFIGS
except ImportError:
    REAL_TASK_CONFIGS = {}


# ============================================================
# Constants
# ============================================================

QPOS_DIM = 7
ACTION_DIM = 7
FORCE_DIM = 6
FULL_ACTION_DIM = 16
TRAIN_IMAGE_HEIGHT = 480
TRAIN_IMAGE_WIDTH = 640
TRAIN_IMAGE_CHANNELS = 3

DEFAULT_CAMERA_NAMES = [
    # Matches /Volume/diana_writing/episode_*.hdf5:
    # observations/images/color, shape (480, 640, 3), RGB uint8.
    "color",
]


# ============================================================
# Helpers
# ============================================================

def _env_bool(name: str, default: bool) -> bool:
    """
    Read boolean environment variable.

    Accepted true:
        1 true yes on

    Accepted false:
        0 false no off
    """

    value = os.environ.get(name)

    if value is None:
        return default

    value = value.strip().lower()

    if value in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return True

    if value in {
        "0",
        "false",
        "no",
        "off",
    }:
        return False

    raise ValueError(
        f"Invalid boolean environment variable "
        f"{name}={value!r}"
    )


# ============================================================
# Hand decoder
# ============================================================

class BinaryHandDecoder:
    """
    Convert continuous ACT hand output into stable binary state.

    Training convention:
        1 = open
        0 = closed

    Hysteresis:

        if current state is OPEN:
            remain open until prediction < close_threshold

        if current state is CLOSED:
            remain closed until prediction > open_threshold

    Example:
        close_threshold = 0.30
        open_threshold  = 0.70

        0.30 ~ 0.70:
            keep previous hand state

    This prevents hand chatter around 0.5.
    """

    OPEN = 1.0
    CLOSED = 0.0

    def __init__(
        self,
        open_threshold: float = 0.70,
        close_threshold: float = 0.30,
        initial_state: float = 1.0,
    ):

        if not (
            0.0
            <= close_threshold
            < open_threshold
            <= 1.0
        ):
            raise ValueError(
                "Need: "
                "0 <= close_threshold "
                "< open_threshold <= 1"
            )

        self.open_threshold = float(
            open_threshold
        )

        self.close_threshold = float(
            close_threshold
        )

        self.initial_state = (
            self.OPEN
            if float(initial_state) >= 0.5
            else self.CLOSED
        )

        self.state = self.initial_state

    def reset(
        self,
        state: Optional[float] = None,
    ):

        if state is None:

            self.state = (
                self.initial_state
            )

        else:

            self.state = (
                self.OPEN
                if float(state) >= 0.5
                else self.CLOSED
            )

    def decode(
        self,
        value: float,
    ) -> float:

        value = float(
            np.clip(
                value,
                0.0,
                1.0,
            )
        )

        if self.state == self.OPEN:

            if value < self.close_threshold:

                self.state = (
                    self.CLOSED
                )

        else:

            if value > self.open_threshold:

                self.state = (
                    self.OPEN
                )

        return float(
            self.state
        )


# ============================================================
# ACT policy wrapper
# ============================================================

class ACTRealPolicy:
    """
    ACT inference wrapper used by bare_hand_combined_policy.py.

    Required runtime API:

        policy.reset()

        action = policy.predict(observation)

    It is also callable:

        action = policy(observation)
    """

    def __init__(
        self,

        ckpt_dir: str,

        ckpt_name: str = "policy_best.ckpt",

        task_name: str = "real_dexman",

        camera_names=None,

        # ====================================================
        # Must match training
        # ====================================================

        chunk_size: int = 100,

        kl_weight: float = 10,

        hidden_dim: int = 512,

        dim_feedforward: int = 3200,

        lr: float = 1e-5,

        # ====================================================
        # Deployment
        # ====================================================

        device: str = "cuda",

        temporal_agg: bool = True,

        temporal_k: float = 0.01,

        # Only used if temporal_agg=False
        query_frequency: int = 1,

        # ====================================================
        # Hand decoding
        # ====================================================

        hand_open_threshold: float = 0.70,

        hand_close_threshold: float = 0.30,

        initial_right_hand: float = 1.0,

        initial_left_hand: float = 1.0,

        verbose: bool = True,
    ):

        # ====================================================
        # Basic configuration
        # ====================================================

        self.ckpt_dir = os.path.abspath(
            os.path.expanduser(
                ckpt_dir
            )
        )

        self.ckpt_name = str(
            ckpt_name
        )

        self.task_name = str(
            task_name
        )

        self.chunk_size = int(
            chunk_size
        )

        self.temporal_agg = bool(
            temporal_agg
        )

        self.temporal_k = float(
            temporal_k
        )

        self.query_frequency = int(
            query_frequency
        )

        self.verbose = bool(
            verbose
        )

        # Force-sensor checkpoints have extra force projection layers.
        # Detect the checkpoint before constructing ACT so the matching
        # detr_vae_ft architecture is used automatically.
        self.ckpt_path = os.path.join(
            self.ckpt_dir,
            self.ckpt_name,
        )
        self._checkpoint_state_dict = None
        self.use_force_model = self._checkpoint_has_force_inputs()

        if self.chunk_size <= 0:
            raise ValueError(
                "chunk_size must be > 0"
            )

        if self.query_frequency <= 0:
            raise ValueError(
                "query_frequency must be > 0"
            )

        # ====================================================
        # Device
        # ====================================================

        if (
            str(device).startswith("cuda")
            and not torch.cuda.is_available()
        ):

            print(
                "[ACT] CUDA requested but "
                "CUDA is unavailable; "
                "falling back to CPU."
            )

            device = "cpu"

        self.device = torch.device(
            device
        )

        # ====================================================
        # Camera names
        # ====================================================

        if camera_names is None:

            if (
                self.task_name
                in REAL_TASK_CONFIGS
                and
                "camera_names"
                in REAL_TASK_CONFIGS[
                    self.task_name
                ]
            ):

                camera_names = (
                    REAL_TASK_CONFIGS[
                        self.task_name
                    ]["camera_names"]
                )

            else:

                camera_names = (
                    DEFAULT_CAMERA_NAMES
                )

        self.camera_names = list(
            camera_names
        )

        if len(
            self.camera_names
        ) == 0:

            raise ValueError(
                "camera_names cannot be empty"
            )

        # ====================================================
        # Statistics
        # ====================================================

        self.stats = (
            self._load_dataset_stats()
        )

        # ====================================================
        # ACT configuration
        #
        # Must match imitate_episodes.py training config.
        # ====================================================

        policy_config = {

            "lr":
                float(lr),

            "num_queries":
                self.chunk_size,

            "kl_weight":
                float(kl_weight),

            "hidden_dim":
                int(hidden_dim),

            "dim_feedforward":
                int(dim_feedforward),

            "lr_backbone":
                1e-5,

            "backbone":
                "resnet18",

            "enc_layers":
                4,

            "dec_layers":
                7,

            "nheads":
                8,

            "camera_names":
                self.camera_names,

            # Must match the right-arm-only training model.
            "state_dim": ACTION_DIM,
            "use_force_model":
                self.use_force_model,
        }

        # ====================================================
        # Build ACT
        # ====================================================

        self.policy = ACTPolicy(
            policy_config
        )

        self._load_checkpoint()

        self.policy.to(
            self.device
        )

        self.policy.eval()

        # ====================================================
        # Hand state decoders
        # ====================================================

        self.right_hand_decoder = (
            BinaryHandDecoder(

                open_threshold=
                    hand_open_threshold,

                close_threshold=
                    hand_close_threshold,

                initial_state=
                    initial_right_hand,
            )
        )

        self.left_hand_decoder = (
            BinaryHandDecoder(

                open_threshold=
                    hand_open_threshold,

                close_threshold=
                    hand_close_threshold,

                initial_state=
                    initial_left_hand,
            )
        )

        # ====================================================
        # Runtime state
        # ====================================================

        self.t = 0
        # Denormalized continuous hand outputs from the most recent
        # prediction, captured before hysteresis/binary decoding.
        self.last_raw_hand_action: Optional[np.ndarray] = None

        # Temporal aggregation prediction history.
        #
        # Each element:
        #
        # {
        #     "start": timestep,
        #     "actions": ndarray(K, 16)
        # }

        self.prediction_history = []

        # Used when temporal aggregation is disabled.

        self.cached_chunk = None

        self.cached_chunk_start = None

        # ====================================================
        # Summary
        # ====================================================

        if self.verbose:

            print()
            print("=" * 72)
            print(
                "DEXMAN ACT REAL POLICY"
            )
            print("=" * 72)

            print(
                "[ACT] checkpoint      :",
                os.path.join(
                    self.ckpt_dir,
                    self.ckpt_name,
                )
            )

            print(
                "[ACT] dataset stats   :",
                os.path.join(
                    self.ckpt_dir,
                    "dataset_stats.pkl",
                )
            )

            print(
                "[ACT] device          :",
                self.device,
            )

            print(
                "[ACT] task            :",
                self.task_name,
            )

            print(
                "[ACT] cameras         :",
                self.camera_names,
            )

            print(
                "[ACT] qpos/action dim :",
                ACTION_DIM,
            )

            print(
                "[ACT] force dim       :",
                FORCE_DIM,
            )

            print(
                "[ACT] chunk size      :",
                self.chunk_size,
            )

            print(
                "[ACT] temporal agg    :",
                self.temporal_agg,
            )

            if self.temporal_agg:

                print(
                    "[ACT] temporal k      :",
                    self.temporal_k,
                )

            else:

                print(
                    "[ACT] query frequency :",
                    self.query_frequency,
                )

            print(
                "[ACT] force           : "
                "raw right wrist, per-channel training Z-score"
            )

            print(
                "[ACT] hands           : "
                "not predicted; held at measured qpos"
            )

            print("=" * 72)
            print()

    # ========================================================
    # Dataset statistics
    # ========================================================

    def _load_dataset_stats(
        self,
    ) -> Dict:

        stats_path = os.path.join(
            self.ckpt_dir,
            "dataset_stats.pkl",
        )

        if not os.path.isfile(
            stats_path
        ):

            raise FileNotFoundError(
                "dataset_stats.pkl not found: "
                f"{stats_path}"
            )

        with open(
            stats_path,
            "rb"
        ) as file:

            # dataset_stats.pkl may have been written by NumPy 2.x, whose
            # pickle path is numpy._core.  The ZED-compatible Python 3.8
            # deployment environment uses NumPy 1.x, where the equivalent
            # implementation lives under numpy.core.
            if not hasattr(np, "_core"):
                sys.modules.setdefault("numpy._core", np.core)
                sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)

            stats = pickle.load(
                file
            )

        required_keys = [

            "qpos_mean",

            "qpos_std",

            "action_mean",

            "action_std",
            "force_mean",
            "force_std",
        ]

        for key in required_keys:

            if key not in stats:

                raise KeyError(
                    f"dataset_stats.pkl "
                    f"does not contain '{key}'"
                )

            stats[key] = np.asarray(
                stats[key],
                dtype=np.float32,
            )

        # ====================================================
        # Validate dimensions
        # ====================================================

        for key in (
            "qpos_mean",
            "qpos_std",
        ):

            if stats[key].shape != (
                QPOS_DIM,
            ):

                raise ValueError(
                    f"{key} must have "
                    f"shape ({QPOS_DIM},), "
                    f"got {stats[key].shape}"
                )

        for key in (
            "action_mean",
            "action_std",
        ):

            if stats[key].shape != (
                ACTION_DIM,
            ):

                raise ValueError(
                    f"{key} must have "
                    f"shape ({ACTION_DIM},), "
                    f"got {stats[key].shape}"
                )

        # ====================================================
        # Prevent divide-by-zero
        # ====================================================

        if np.any(
            stats["qpos_std"]
            <= 0
        ):

            raise ValueError(
                "qpos_std contains "
                "non-positive values"
            )

        if np.any(
            stats["action_std"]
            <= 0
        ):

            raise ValueError(
                "action_std contains "
                "non-positive values"
            )

        for key in ("force_mean", "force_std"):
            if stats[key].shape != (FORCE_DIM,) or not np.isfinite(stats[key]).all():
                raise ValueError(f"{key} must contain {FORCE_DIM} finite values")
        if (stats["force_std"] < 1e-2).any():
            raise ValueError("Expected force_std >= 0.01 from utils_f_norm_raw")

        return stats

    # ========================================================
    # Checkpoint loading
    # ========================================================

    def _checkpoint_has_force_inputs(self):
        """Inspect checkpoint keys before constructing the ACT network."""
        if not os.path.isfile(self.ckpt_path):
            raise FileNotFoundError(
                "ACT checkpoint not found: "
                f"{self.ckpt_path}"
            )

        checkpoint = torch.load(
            self.ckpt_path,
            map_location="cpu",
        )
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if not isinstance(checkpoint, dict):
            raise TypeError(
                "ACT checkpoint must contain a state_dict mapping"
            )

        self._checkpoint_state_dict = checkpoint

        # Both the 7-D right-arm model (detr_vae.py) and the old 16-D
        # force model (detr_vae_ft.py) contain force projection layers.
        # Therefore, checking only for input_proj_force/force_proj is not
        # sufficient to select the correct model builder.  The action-head
        # output dimension uniquely identifies the two checkpoint formats.
        action_head_key = next(
            (
                key
                for key in checkpoint.keys()
                if key.endswith("action_head.weight")
            ),
            None,
        )
        if action_head_key is None:
            raise KeyError(
                "ACT checkpoint does not contain action_head.weight; "
                "cannot determine whether it is the 7-D or 16-D model"
            )

        action_dim = int(checkpoint[action_head_key].shape[0])
        if action_dim == ACTION_DIM:
            # 7-D right-arm checkpoint -> detr/models/detr_vae.py.
            # This model still consumes the right-arm 6-D force input;
            # use_force_model here selects the VAE implementation, not
            # whether force observations are used at runtime.
            use_force = False
            model_name = "detr_vae (7-D right arm + 6-D force)"
        elif action_dim == FULL_ACTION_DIM:
            # Legacy 16-D checkpoint -> detr/models/detr_vae_ft.py.
            use_force = True
            model_name = "detr_vae_ft (16-D + 12-D force)"
        else:
            raise ValueError(
                "Unsupported ACT checkpoint action dimension: "
                f"{action_dim}; expected {ACTION_DIM} (7-D) or "
                f"{FULL_ACTION_DIM} (16-D)"
            )

        if self.verbose:
            print("[ACT] model architecture:", model_name)
        return use_force

    def _load_checkpoint(
        self,
    ):

        ckpt_path = os.path.join(
            self.ckpt_dir,
            self.ckpt_name,
        )

        if not os.path.isfile(
            ckpt_path
        ):

            raise FileNotFoundError(
                "ACT checkpoint not found: "
                f"{ckpt_path}"
            )

        if self.verbose:

            print(
                "[ACT] Loading checkpoint:",
                ckpt_path,
            )

        checkpoint = self._checkpoint_state_dict
        if checkpoint is None:
            checkpoint = torch.load(
                ckpt_path,
                map_location=self.device,
            )

        # The current training pipeline normally saves
        # policy.state_dict() directly.
        #
        # This fallback also permits:
        #
        # {
        #     "state_dict": ...
        # }

        if (
            isinstance(
                checkpoint,
                dict
            )
            and
            "state_dict"
            in checkpoint
        ):

            checkpoint = (
                checkpoint[
                    "state_dict"
                ]
            )

        loading_status = (
            self.policy.load_state_dict(
                checkpoint
            )
        )

        if self.verbose:

            print(
                "[ACT] load_state_dict:",
                loading_status,
            )

    # ========================================================
    # Reset
    # ========================================================

    def reset(
        self,
        observation: Optional[Dict] = None,
    ):
        """
        Reset ACT runtime state.

        bare_hand_combined_policy.py calls reset()
        immediately after loading the policy, so observation
        must remain optional.
        """

        self.t = 0

        self.last_raw_hand_action = None

        self.prediction_history = []

        self.cached_chunk = None

        self.cached_chunk_start = None

        # ====================================================
        # If an observation is explicitly supplied later,
        # initialize hand decoder using measured hand states.
        # ====================================================

        if observation is not None:

            qpos = np.asarray(
                observation.get(
                    "qpos"
                ),
                dtype=np.float32,
            )

            if qpos.shape == (FULL_ACTION_DIM,):
                self.right_hand_decoder.reset(qpos[7])
                self.left_hand_decoder.reset(qpos[15])
            else:
                self.right_hand_decoder.reset()
                self.left_hand_decoder.reset()

        else:

            self.right_hand_decoder.reset()

            self.left_hand_decoder.reset()

        if self.verbose:

            print(
                "[ACT] Runtime state reset."
            )

    # ========================================================
    # Observation validation
    # ========================================================

    def _validate_observation(
        self,
        observation: Dict,
    ):

        if not isinstance(
            observation,
            dict,
        ):

            raise TypeError(
                "ACT observation must be dict"
            )

        for key in (
            "qpos",
            "force",
            "images",
        ):

            if key not in observation:

                raise KeyError(
                    f"ACT observation "
                    f"missing '{key}'"
                )

        # ====================================================
        # qpos
        # ====================================================

        qpos = np.asarray(
            observation["qpos"]
        )

        if qpos.shape != (
            FULL_ACTION_DIM,
        ):

            raise ValueError(
                f"qpos must have full shape ({FULL_ACTION_DIM},), "
                f"got {qpos.shape}"
            )

        if not np.isfinite(
            qpos
        ).all():

            raise RuntimeError(
                "qpos contains NaN or Inf"
            )

        # ====================================================
        # force
        # ====================================================

        force = np.asarray(
            observation["force"]
        )

        if force.shape not in ((FORCE_DIM,), (12,)):

            raise ValueError(
                f"force must have "
                f"shape ({FORCE_DIM},), "
                f"got {force.shape}"
            )

        if not np.isfinite(
            force
        ).all():

            raise RuntimeError(
                "force contains NaN or Inf"
            )

        # ====================================================
        # images
        # ====================================================

        images = observation[
            "images"
        ]

        if not isinstance(
            images,
            dict,
        ):

            raise TypeError(
                "observation['images'] "
                "must be dict"
            )

        for camera_name in (
            self.camera_names
        ):

            if camera_name not in images:

                raise KeyError(
                    f"Missing camera "
                    f"'{camera_name}'"
                )

            image = images[
                camera_name
            ]

            if image is None:

                raise RuntimeError(
                    f"Camera "
                    f"{camera_name} "
                    "returned None"
                )

    # ========================================================
    # qpos preprocessing
    # ========================================================

    def _preprocess_qpos(
        self,
        qpos_numpy: np.ndarray,
    ) -> torch.Tensor:

        qpos_numpy = np.asarray(
            qpos_numpy,
            dtype=np.float32,
        )

        if qpos_numpy.shape != (FULL_ACTION_DIM,):
            raise ValueError(
                f"full qpos must have shape ({FULL_ACTION_DIM},), got {qpos_numpy.shape}"
            )

        # The checkpoint was trained with right-arm qpos only.
        qpos_right = qpos_numpy[0:QPOS_DIM]
        qpos_normalized = (

            qpos_right
            -
            self.stats[
                "qpos_mean"
            ]

        ) / self.stats[
            "qpos_std"
        ]

        qpos_tensor = (
            torch.from_numpy(
                qpos_normalized
            )
            .float()
            .to(
                self.device
            )
            .unsqueeze(0)
        )

        return qpos_tensor

    # ========================================================
    # Force preprocessing
    # ========================================================

    def _preprocess_force(
        self,
        force_numpy: np.ndarray,
    ) -> torch.Tensor:
        """Standardize raw right-wrist channels exactly as in utils_f_norm_raw."""
        force_numpy = np.asarray(
            force_numpy,
            dtype=np.float32,
        )

        if force_numpy.shape == (12,):
            force_numpy = force_numpy[0:FORCE_DIM]
        elif force_numpy.shape != (FORCE_DIM,):
            raise ValueError(
                f"force must have shape (12,) or ({FORCE_DIM},), got {force_numpy.shape}"
            )

        force_numpy = (force_numpy - self.stats["force_mean"]) / self.stats["force_std"]
        force_tensor = (
            torch.from_numpy(
                force_numpy
            )
            .float()
            .to(
                self.device
            )
            .unsqueeze(0)
        )

        return force_tensor

    # ========================================================
    # Image preprocessing
    # ========================================================

    def _preprocess_images(
        self,
        images: Dict,
    ) -> torch.Tensor:
        """
        Input:
            RGB uint8 H x W x 3

        Output:
            1 x N_cam x 3 x H x W
            float32 in [0,1]

        The RealSense adapter must provide RGB frames before this point;
        this function does not perform an implicit BGR/RGB conversion.
        """

        image_list = []

        reference_shape = None

        for camera_name in (
            self.camera_names
        ):

            image = np.asarray(
                images[
                    camera_name
                ]
            )

            expected_shape = (
                TRAIN_IMAGE_HEIGHT,
                TRAIN_IMAGE_WIDTH,
                TRAIN_IMAGE_CHANNELS,
            )
            # Training uses the RealSense RGB stream directly as uint8 HWC.
            # Keep deployment identical: no crop, resize, or channel swap.
            if image.shape != expected_shape:

                raise ValueError(
                    f"{camera_name}: expected RGB image shape "
                    f"{expected_shape}, got {image.shape}"
                )

            if image.dtype != np.uint8:

                raise ValueError(
                    f"{camera_name}: expected uint8 like training data, "
                    f"got {image.dtype}"
                )

            if reference_shape is None:

                reference_shape = (
                    image.shape[:2]
                )

            elif (
                image.shape[:2]
                != reference_shape
            ):

                raise ValueError(
                    "All ACT camera images "
                    "must have equal H,W. "
                    f"{camera_name}: "
                    f"{image.shape[:2]}, "
                    f"expected "
                    f"{reference_shape}"
                )

            # H W C -> C H W

            image = np.transpose(
                image,
                (2, 0, 1),
            )

            image_list.append(
                image
            )

        image_numpy = np.stack(
            image_list,
            axis=0,
        )

        image_tensor = (
            torch.from_numpy(
                image_numpy
            )
            .float()
            .to(
                self.device
            )
            / 255.0
        )

        # N_cam x 3 x H x W
        # ->
        # 1 x N_cam x 3 x H x W

        image_tensor = (
            image_tensor.unsqueeze(0)
        )

        return image_tensor

    # ========================================================
    # ACT query
    # ========================================================

    def _query_act(
        self,
        observation: Dict,
    ) -> np.ndarray:

        qpos = self._preprocess_qpos(
            observation[
                "qpos"
            ]
        )

        force = self._preprocess_force(
            observation[
                "force"
            ]
        )

        images = (
            self._preprocess_images(
                observation[
                    "images"
                ]
            )
        )

        with torch.inference_mode():

            all_actions = self.policy(
                qpos,
                images,
                force,
            )

        # Defensive compatibility
        # if policy wrapper returns tuple.

        if isinstance(
            all_actions,
            tuple,
        ):

            all_actions = (
                all_actions[0]
            )

        if all_actions.ndim != 3:

            raise RuntimeError(
                "ACT output must have "
                "shape [B, chunk, D], "
                f"got "
                f"{tuple(all_actions.shape)}"
            )

        if all_actions.shape[0] != 1:

            raise RuntimeError(
                "Real deployment expects "
                "ACT batch size = 1"
            )

        if (
            all_actions.shape[2]
            != ACTION_DIM
        ):

            raise RuntimeError(
                "ACT output action dim "
                f"must be {ACTION_DIM}, "
                f"got "
                f"{all_actions.shape[2]}"
            )

        all_actions = (
            all_actions[0]
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32
            )
        )

        return all_actions

    # ========================================================
    # Temporal aggregation history
    # ========================================================

    def _add_prediction_chunk(
        self,
        start_t: int,
        chunk: np.ndarray,
    ):

        self.prediction_history.append(
            {
                "start":
                    int(
                        start_t
                    ),

                "actions":
                    chunk,
            }
        )

        # Remove chunks whose final action
        # lies before the current timestep.

        current_t = self.t

        self.prediction_history = [

            item

            for item
            in self.prediction_history

            if (
                item["start"]
                +
                len(
                    item["actions"]
                )
                >
                current_t
            )
        ]

    def _temporal_action(
        self,
        timestep: int,
    ) -> np.ndarray:
        """
        Combine all overlapping ACT predictions
        for the current timestep.
        """

        candidates = []

        for item in (
            self.prediction_history
        ):

            local_index = (

                timestep
                -
                item["start"]
            )

            if (
                0
                <= local_index
                <
                len(
                    item["actions"]
                )
            ):

                candidates.append(

                    item[
                        "actions"
                    ][
                        local_index
                    ]
                )

        if len(
            candidates
        ) == 0:

            raise RuntimeError(
                "No temporal ACT "
                f"prediction available "
                f"at t={timestep}"
            )

        candidates = np.stack(
            candidates,
            axis=0,
        )

        weights = np.exp(

            -self.temporal_k

            * np.arange(
                len(
                    candidates
                ),
                dtype=np.float32,
            )
        )

        weights = (
            weights
            /
            weights.sum()
        )

        action = np.sum(

            candidates

            * weights[
                :, None
            ],

            axis=0,
        )

        return action.astype(
            np.float32
        )

    # ========================================================
    # Non-temporal chunk execution
    # ========================================================

    def _chunk_action(
        self,
        observation: Dict,
        timestep: int,
    ) -> np.ndarray:

        need_new_query = (

            self.cached_chunk
            is None

            or

            self.cached_chunk_start
            is None

            or

            (
                timestep
                -
                self.cached_chunk_start
            )
            >=
            self.query_frequency
        )

        if need_new_query:

            self.cached_chunk = (
                self._query_act(
                    observation
                )
            )

            self.cached_chunk_start = (
                timestep
            )

        local_index = (

            timestep
            -
            self.cached_chunk_start
        )

        # Query again if index exceeded
        # available chunk.

        if (
            local_index
            >=
            len(
                self.cached_chunk
            )
        ):

            self.cached_chunk = (
                self._query_act(
                    observation
                )
            )

            self.cached_chunk_start = (
                timestep
            )

            local_index = 0

        return self.cached_chunk[
            local_index
        ]

    # ========================================================
    # Action denormalization
    # ========================================================

    def _denormalize_action(
        self,
        raw_action: np.ndarray,
    ) -> np.ndarray:

        raw_action = np.asarray(
            raw_action,
            dtype=np.float32,
        )

        if raw_action.shape != (
            ACTION_DIM,
        ):

            raise ValueError(
                "raw ACT action must "
                f"have shape ({ACTION_DIM},), "
                f"got {raw_action.shape}"
            )

        action = (

            raw_action

            *
            self.stats[
                "action_std"
            ]

            +
            self.stats[
                "action_mean"
            ]
        )

        return action.astype(
            np.float64
        )

    # ========================================================
    # Hand output decoding
    # ========================================================

    def _decode_hands(
        self,
        action: np.ndarray,
    ) -> np.ndarray:

        action = np.asarray(
            action,
            dtype=np.float64,
        ).copy()

        right_prediction = float(
            action[7]
        )

        left_prediction = float(
            action[15]
        )

        action[7] = (
            self.right_hand_decoder.decode(
                right_prediction
            )
        )

        action[15] = (
            self.left_hand_decoder.decode(
                left_prediction
            )
        )

        return action

    # ========================================================
    # Public API
    # ========================================================

    def predict(
        self,
        observation: Dict,
    ) -> np.ndarray:
        """
        Called directly by bare_hand_combined_policy.py.

        Returns:
            np.ndarray shape (16,)

        Hand dimensions are guaranteed to be
        exactly 0.0 or 1.0.
        """

        self._validate_observation(
            observation
        )

        timestep = self.t

        # ====================================================
        # Temporal aggregation:
        #
        # Query ACT every control cycle.
        # ====================================================

        if self.temporal_agg:

            new_chunk = (
                self._query_act(
                    observation
                )
            )

            self._add_prediction_chunk(
                timestep,
                new_chunk,
            )

            raw_action = (
                self._temporal_action(
                    timestep
                )
            )

        # ====================================================
        # Normal chunk mode
        # ====================================================

        else:

            raw_action = (
                self._chunk_action(
                    observation,
                    timestep,
                )
            )

        # ====================================================
        # Statistical action denormalization
        # ====================================================

        action = (
            self._denormalize_action(
                raw_action
            )
        )

        # The model predicts only the right arm. Reconstruct the full command
        # while holding both hands and the left arm at their measured values.
        qpos_full = np.asarray(
            observation["qpos"],
            dtype=np.float64,
        ).copy()
        if qpos_full.shape != (FULL_ACTION_DIM,):
            raise ValueError(
                f"qpos must have shape ({FULL_ACTION_DIM},), got {qpos_full.shape}"
            )
        right_action = action.copy()
        full_action = qpos_full.copy()
        full_action[0:ACTION_DIM] = right_action

        # No hand dimensions are predicted by this model.
        self.last_raw_hand_action = full_action[[7, 15]].astype(
            np.float32,
            copy=True,
        )
        action = full_action

        if not np.isfinite(
            action
        ).all():

            raise RuntimeError(
                "ACT action contains "
                "NaN or Inf"
            )

        self.t += 1

        return action

    def __call__(
        self,
        observation: Dict,
    ) -> np.ndarray:

        return self.predict(
            observation
        )


# ============================================================
# Runtime factory
# ============================================================

def load_policy():
    """
    No-argument policy factory expected by:

        bare_hand_combined_policy.py

    The real-robot runtime dynamically imports this file and executes:

        module.load_policy()

    Therefore deployment configuration is supplied by
    environment variables rather than modifying the
    hardware runtime.


    Required
    --------

    ACT_CKPT_DIR

        Directory containing:

            policy_best.ckpt
            dataset_stats.pkl


    Optional
    --------

    ACT_CKPT_NAME
        default: policy_best.ckpt

    ACT_TASK_NAME
        default: real_dexman

    ACT_CHUNK_SIZE
        default: 100

    ACT_KL_WEIGHT
        default: 10

    ACT_HIDDEN_DIM
        default: 512

    ACT_DIM_FEEDFORWARD
        default: 3200

    ACT_LR
        default: 1e-5

    ACT_DEVICE
        default: cuda

    ACT_TEMPORAL_AGG
        default: true

    ACT_TEMPORAL_K
        default: 0.01

    ACT_QUERY_FREQUENCY
        default: 1

    ACT_HAND_OPEN_THRESHOLD
        default: 0.70

    ACT_HAND_CLOSE_THRESHOLD
        default: 0.30

    ACT_INITIAL_RIGHT_HAND
        default: 1

    ACT_INITIAL_LEFT_HAND
        default: 1

    ACT_VERBOSE
        default: true
    """

    # ========================================================
    # Required checkpoint directory
    # ========================================================

    ckpt_dir = os.environ.get(
        "ACT_CKPT_DIR"
    )

    if not ckpt_dir:

        raise RuntimeError(
            "\n"
            "ACT_CKPT_DIR is not set.\n"
            "\n"
            "Example:\n"
            "\n"
            "  export ACT_CKPT_DIR="
            "/home/ubuntu/act-dexman/"
            "ckpt_real_dexman\n"
        )

    ckpt_dir = os.path.abspath(
        os.path.expanduser(
            ckpt_dir
        )
    )

    # ========================================================
    # Read optional configuration
    # ========================================================

    ckpt_name = os.environ.get(
        "ACT_CKPT_NAME",
        "policy_best.ckpt",
    )

    task_name = os.environ.get(
        "ACT_TASK_NAME",
        "real_dexman",
    )

    chunk_size = int(
        os.environ.get(
            "ACT_CHUNK_SIZE",
            "100",
        )
    )

    kl_weight = float(
        os.environ.get(
            "ACT_KL_WEIGHT",
            "10",
        )
    )

    hidden_dim = int(
        os.environ.get(
            "ACT_HIDDEN_DIM",
            "512",
        )
    )

    dim_feedforward = int(
        os.environ.get(
            "ACT_DIM_FEEDFORWARD",
            "3200",
        )
    )

    lr = float(
        os.environ.get(
            "ACT_LR",
            "1e-5",
        )
    )

    device = os.environ.get(
        "ACT_DEVICE",
        "cuda",
    )

    temporal_agg = _env_bool(
        "ACT_TEMPORAL_AGG",
        True,
    )

    temporal_k = float(
        os.environ.get(
            "ACT_TEMPORAL_K",
            "0.01",
        )
    )

    query_frequency = int(
        os.environ.get(
            "ACT_QUERY_FREQUENCY",
            "1",
        )
    )

    hand_open_threshold = float(
        os.environ.get(
            "ACT_HAND_OPEN_THRESHOLD",
            "0.70",
        )
    )

    hand_close_threshold = float(
        os.environ.get(
            "ACT_HAND_CLOSE_THRESHOLD",
            "0.30",
        )
    )

    initial_right_hand = float(
        os.environ.get(
            "ACT_INITIAL_RIGHT_HAND",
            "1",
        )
    )

    initial_left_hand = float(
        os.environ.get(
            "ACT_INITIAL_LEFT_HAND",
            "1",
        )
    )

    verbose = _env_bool(
        "ACT_VERBOSE",
        True,
    )

    # ========================================================
    # Validate required files early
    # ========================================================

    checkpoint_path = os.path.join(
        ckpt_dir,
        ckpt_name,
    )

    stats_path = os.path.join(
        ckpt_dir,
        "dataset_stats.pkl",
    )

    if not os.path.isfile(
        checkpoint_path
    ):

        raise FileNotFoundError(
            "ACT checkpoint does not exist:\n"
            f"  {checkpoint_path}"
        )

    if not os.path.isfile(
        stats_path
    ):

        raise FileNotFoundError(
            "ACT dataset statistics "
            "do not exist:\n"
            f"  {stats_path}"
        )

    # ========================================================
    # Print configuration BEFORE loading large network
    # ========================================================

    if verbose:

        print()
        print("=" * 72)
        print(
            "Loading ACT policy from runtime factory"
        )
        print("=" * 72)

        print(
            "ACT_CKPT_DIR              =",
            ckpt_dir,
        )

        print(
            "ACT_CKPT_NAME             =",
            ckpt_name,
        )

        print(
            "ACT_TASK_NAME             =",
            task_name,
        )

        print(
            "ACT_CHUNK_SIZE            =",
            chunk_size,
        )

        print(
            "ACT_KL_WEIGHT             =",
            kl_weight,
        )

        print(
            "ACT_HIDDEN_DIM            =",
            hidden_dim,
        )

        print(
            "ACT_DIM_FEEDFORWARD       =",
            dim_feedforward,
        )

        print(
            "ACT_DEVICE                =",
            device,
        )

        print(
            "ACT_TEMPORAL_AGG          =",
            temporal_agg,
        )

        print(
            "ACT_TEMPORAL_K            =",
            temporal_k,
        )

        print(
            "ACT_HAND_OPEN_THRESHOLD   =",
            hand_open_threshold,
        )

        print(
            "ACT_HAND_CLOSE_THRESHOLD  =",
            hand_close_threshold,
        )

        print("=" * 72)
        print()

    # ========================================================
    # Construct ACT policy
    # ========================================================

    return ACTRealPolicy(

        ckpt_dir=
            ckpt_dir,

        ckpt_name=
            ckpt_name,

        task_name=
            task_name,

        chunk_size=
            chunk_size,

        kl_weight=
            kl_weight,

        hidden_dim=
            hidden_dim,

        dim_feedforward=
            dim_feedforward,

        lr=
            lr,

        device=
            device,

        temporal_agg=
            temporal_agg,

        temporal_k=
            temporal_k,

        query_frequency=
            query_frequency,

        hand_open_threshold=
            hand_open_threshold,

        hand_close_threshold=
            hand_close_threshold,

        initial_right_hand=
            initial_right_hand,

        initial_left_hand=
            initial_left_hand,

        verbose=
            verbose,
    )


# ============================================================
# Optional direct initialization test
# ============================================================

if __name__ == "__main__":

    print(
        "Testing act_real_policy.py "
        "configuration and model loading..."
    )

    policy = load_policy()

    print()
    print(
        "[OK] ACT policy loaded successfully."
    )

    print(
        "[INFO] No robot commands were sent."
    )

    print(
        "[INFO] Run through "
        "bare_hand_combined_policy.py "
        "for real deployment."
    )
