"""Run ACT on a contiguous HDF5 segment and compare predicted/recorded actions.

The script uses the same inference path as deployment: the model receives only
the observation (qpos, force and camera images), and the first/selected element
of its action chunk is compared with the recorded ``/action`` value.

Example::

    python offline_validate.py \
        --ckpt ckpt/policy_best.ckpt \
        --dataset-dir data \
        --episode 0 --start-ts 100 --num-frames 200 \
        --chunk-size 100 --output ckpt/offline_ep0.png
"""

import argparse
import os
import pickle
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import transforms

from detr.main import get_args_parser
from detr.models import build_ACT_model
from utils import get_norm_stats


DEFAULT_CAMERAS = ["color"]
DEFAULT_DATASET_DIR = "/Volume/diana_writing"


def parse_args():
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default=os.path.join(repo_dir, "ckpt", "policy_best.ckpt"),
                        help="ACT checkpoint (default: ckpt/policy_best.ckpt)")
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        help="directory containing episode_XXXX.hdf5 files",
    )
    parser.add_argument(
        "--episode",
        type=int,
        default=1,
        help="numeric episode id; 42 reads episode_0042.hdf5",
    )
    parser.add_argument(
        "--episode-file",
        default=None,
        help="explicit episode filename/path, e.g. episode_0042.hdf5; overrides --episode",
    )
    parser.add_argument("--start-ts", type=int, default=0, help="first observation timestep")
    parser.add_argument("--num-frames", type=int, default=100,
                        help="number of consecutive observations")
    parser.add_argument("--chunk-size", type=int, default=100,
                        help="number of actions predicted by ACT")
    parser.add_argument("--horizon-index", type=int, default=0,
                        help="chunk element to compare (0 is the action at the current timestep)")
    parser.add_argument("--target-mode", choices=("raw", "next"), default="raw",
                        help="compare action[t] or action[t+1] for observation t")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dim-feedforward", type=int, default=3200)
    parser.add_argument("--enc-layers", type=int, default=4)
    parser.add_argument("--dec-layers", type=int, default=7)
    parser.add_argument("--nheads", type=int, default=8)
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--camera-names", nargs="+", default=DEFAULT_CAMERAS)
    parser.add_argument("--stats", default=None,
                        help="dataset_stats.pkl (default: next to checkpoint)")
    parser.add_argument("--num-episodes", type=int, default=None,
                        help="episodes used if stats must be recomputed")
    parser.add_argument("--output", default=None, help="PNG output path")
    parser.add_argument("--device", default=None, help="torch device; defaults to cuda when available")
    parser.add_argument("--filter", choices=("none", "moving_average", "savgol"),
                        default="savgol", help="filter applied to model predictions")
    parser.add_argument("--filter-window", type=int, default=9,
                        help="filter window in frames; Savitzky-Golay window must be odd")
    parser.add_argument("--filter-polyorder", type=int, default=2,
                        help="Savitzky-Golay polynomial order")
    return parser.parse_args()


def load_stats(args):
    stats_path = args.stats or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                                             "dataset_stats.pkl")
    if os.path.isfile(stats_path):
        with open(stats_path, "rb") as handle:
            try:
                stats = pickle.load(handle)
            except ModuleNotFoundError as exc:
                if exc.name != "numpy._core":
                    raise
                # NumPy 2.x pickles reference numpy._core; NumPy 1.x exposes
                # the same implementation as numpy.core.
                sys.modules["numpy._core"] = np.core
                sys.modules["numpy._core.multiarray"] = np.core.multiarray
                handle.seek(0)
                stats = pickle.load(handle)
        print(f"Loaded normalization stats: {stats_path}")
        return stats

    episode_count = args.num_episodes
    if episode_count is None:
        episode_count = len([
            name for name in os.listdir(args.dataset_dir)
            if name.startswith("episode_") and name.endswith((".hdf5", ".h5"))
        ])
    if episode_count <= 0:
        raise FileNotFoundError(f"No stats file at {stats_path} and no HDF5 episodes found")
    print(f"No stats file at {stats_path}; recomputing from {episode_count} episodes")
    return get_norm_stats(args.dataset_dir, episode_count)


def load_checkpoint_state_dict(path, device):
    try:
        checkpoint = torch.load(path, map_location=device)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load checkpoint {path!r}. It may be incomplete or "
            "not a PyTorch checkpoint; verify the file was copied fully.") from exc
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a model state_dict")
    # imitate_episodes.py saves ACTPolicy.state_dict(), whose keys are
    # prefixed with ``model.``. Other wrappers commonly use ``module.``.
    # Strip a wrapper prefix when every entry has the same prefix.
    for prefix in ("module.", "model."):
        if checkpoint and all(key.startswith(prefix) for key in checkpoint):
            checkpoint = {key[len(prefix):]: value for key, value in checkpoint.items()}
    return checkpoint


def checkpoint_action_dim(state_dict):
    for key, value in state_dict.items():
        if key.endswith("action_head.weight") and hasattr(value, "shape"):
            return int(value.shape[0])
    raise KeyError("Checkpoint does not contain action_head.weight")


def take_training_slices(qpos, force, actions, qpos_dim, action_dim):
    """Match utils.py: right arm is [0:7], right-wrist force is [0:6]."""
    if qpos.shape[1] < qpos_dim or actions.shape[1] < action_dim:
        raise ValueError(
            "Normalization/data dimension mismatch: "
            f"qpos={qpos.shape[1]} (stats={qpos_dim}), "
            f"action={actions.shape[1]} (stats={action_dim})")
    if qpos.shape[1] != qpos_dim:
        print(f"Using qpos [:, :{qpos_dim}] from {qpos.shape[1]}D observations")
        qpos = qpos[:, :qpos_dim]
    if actions.shape[1] != action_dim:
        print(f"Using action [:, :{action_dim}] from {actions.shape[1]}D actions")
        actions = actions[:, :action_dim]
    # 7D checkpoints consume the right wrist only. 16D checkpoints consume
    # the stored 12D bimanual force vector.
    force_dim = 6 if qpos_dim == 7 else force.shape[1]
    if force.shape[1] < force_dim:
        raise ValueError(
            f"force dimension {force.shape[1]} is smaller than the model input {force_dim}")
    if force.shape[1] != force_dim:
        print(f"Using force [:, :{force_dim}] from {force.shape[1]}D force")
        force = force[:, :force_dim]
    return qpos, force, actions


def build_model(args, device):
    # get_args_parser has required training-only arguments. Supplying harmless
    # placeholders lets this standalone validator reuse the project builder.
    model_args = get_args_parser().parse_args([
        "--ckpt_dir", "/tmp/offline_validate",
        "--policy_class", "ACT",
        "--task_name", "offline",
        "--seed", "0",
        "--num_epochs", "1",
    ])
    checkpoint = load_checkpoint_state_dict(args.ckpt, device)
    action_dim = checkpoint_action_dim(checkpoint)
    # use_force_model selects detr_vae_ft.py, the legacy 16D + 12D model.
    # A 7D action head is detr_vae.py: right arm 7D and right-wrist force 6D.
    if action_dim == 7:
        model_args.use_force_model = False
        print("Building 7D right-arm force model (detr_vae)")
    elif action_dim == 16:
        model_args.use_force_model = True
        print("Building 16D force model (detr_vae_ft)")
    else:
        raise ValueError(
            f"Unsupported checkpoint action dimension {action_dim}; expected 7 or 16")
    for name in ("backbone", "camera_names", "hidden_dim", "dim_feedforward",
                 "enc_layers", "dec_layers", "nheads"):
        setattr(model_args, name, getattr(args, name))
    model_args.num_queries = args.chunk_size
    model = build_ACT_model(model_args).to(device)

    # Older training code included one extra encoder special token, so its
    # ``pos_table`` has length num_queries + 3 instead of num_queries + 2.
    # pos_table is only consumed by the training-time latent encoder and has no
    # effect during this inference-only run. Ignore that one shape difference,
    # while still rejecting every other incompatible tensor.
    model_state = model.state_dict()
    ignored_missing = set()
    filtered_checkpoint = {}
    shape_mismatch = []
    for key, value in checkpoint.items():
        if key in model_state and hasattr(value, "shape") and value.shape != model_state[key].shape:
            if key == "pos_table":
                ignored_missing.add(key)
                print(f"Ignoring legacy pos_table shape {tuple(value.shape)}; "
                      f"current shape is {tuple(model_state[key].shape)}")
                continue
            shape_mismatch.append(f"{key}: checkpoint={tuple(value.shape)}, "
                                 f"model={tuple(model_state[key].shape)}")
        filtered_checkpoint[key] = value
    if shape_mismatch:
        raise RuntimeError("Checkpoint/model tensor shape mismatch: " + "; ".join(shape_mismatch))

    load_result = model.load_state_dict(filtered_checkpoint, strict=False)
    missing_keys = [key for key in load_result.missing_keys if key not in ignored_missing]
    if missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/model mismatch: "
            f"missing={missing_keys}, unexpected={load_result.unexpected_keys}")
    model.eval()
    return model


def resolve_episode_path(dataset_dir, episode, episode_file=None):
    # The writing dataset uses episode_XXXX.hdf5, for example
    # episode_0042.hdf5. Keep compatibility with the older episode_newN format.
    if episode_file:
        explicit = episode_file
        if not os.path.isabs(explicit):
            explicit = os.path.join(dataset_dir, explicit)
        if os.path.isfile(explicit):
            return explicit
        raise FileNotFoundError(f"Episode file does not exist: {explicit}")

    candidates = [
        os.path.join(dataset_dir, f"episode_{episode:04d}.hdf5"),
        os.path.join(dataset_dir, f"episode_{episode:04d}.h5"),
        os.path.join(dataset_dir, f"episode_{episode:03d}.hdf5"),
        os.path.join(dataset_dir, f"episode_{episode:03d}.h5"),
        os.path.join(dataset_dir, f"episode_{episode}.hdf5"),
        os.path.join(dataset_dir, f"episode_{episode}.h5"),
        os.path.join(dataset_dir, f"episode_new{episode}.hdf5"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"Could not find episode {episode} in {dataset_dir}; checked: "
        + ", ".join(candidates)
    )


def load_episode(path, camera_names, start_ts, num_frames):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as root:
        required = ("/observations/qpos", "/observations/force", "/action")
        missing = [key for key in required if key not in root]
        missing += [f"/observations/images/{name}" for name in camera_names
                    if f"/observations/images/{name}" not in root]
        if missing:
            raise KeyError(f"{path} is missing datasets: {', '.join(missing)}")
        episode_len = root["/action"].shape[0]
        first = min(start_ts, episode_len)
        last = min(first + num_frames, episode_len)
        # qpos/force/action are small; image arrays are deliberately sliced so
        # a full multi-gigabyte episode is never loaded into memory.
        qpos = root["/observations/qpos"][first:last]
        force = root["/observations/force"][first:last]
        actions = root["/action"][()]
        images = [root[f"/observations/images/{name}"][first:last]
                  for name in camera_names]
        full_lengths = [root["/observations/qpos"].shape[0],
                        root["/observations/force"].shape[0], episode_len]
        full_lengths += [root[f"/observations/images/{name}"].shape[0]
                         for name in camera_names]
    if len(set(full_lengths)) != 1:
        raise ValueError(f"Observation/action lengths do not match: {full_lengths}")
    return first, last, episode_len, qpos, force, actions, images


def filter_predictions(predictions, method, window, polyorder):
    """Smooth predictions along time while leaving the recorded target intact."""
    if method == "none" or len(predictions) < 3:
        return predictions.copy(), 1
    if window < 3:
        raise ValueError("--filter-window must be at least 3")
    window = min(window, len(predictions))
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return predictions.copy(), 1

    if method == "savgol":
        if polyorder < 0 or polyorder >= window:
            raise ValueError("--filter-polyorder must be in [0, filter-window)")
        try:
            from scipy.signal import savgol_filter
        except ImportError as exc:
            raise RuntimeError("Savitzky-Golay filtering requires scipy") from exc
        filtered = savgol_filter(predictions, window_length=window,
                                 polyorder=polyorder, axis=0, mode="interp")
    elif method == "moving_average":
        kernel = np.ones(window, dtype=np.float32) / window
        pad = window // 2
        padded = np.pad(predictions, ((pad, pad), (0, 0)), mode="edge")
        filtered = np.stack([np.convolve(padded[:, dim], kernel, mode="valid")
                             for dim in range(predictions.shape[1])], axis=1)
    else:
        raise ValueError(f"Unknown filter method: {method}")
    return np.asarray(filtered, dtype=np.float32), window


def main(args):
    if args.episode < 0 or args.start_ts < 0:
        raise ValueError("--episode and --start-ts must be non-negative")
    if args.num_frames <= 0 or args.chunk_size <= 0:
        raise ValueError("--num-frames and --chunk-size must be positive")
    if not 0 <= args.horizon_index < args.chunk_size:
        raise ValueError("--horizon-index must be in [0, chunk-size)")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    stats = load_stats(args)
    qpos_mean = np.asarray(stats["qpos_mean"], dtype=np.float32)
    qpos_std = np.asarray(stats["qpos_std"], dtype=np.float32)
    action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
    action_std = np.asarray(stats["action_std"], dtype=np.float32)
    if np.any(qpos_std <= 0) or np.any(action_std <= 0):
        raise ValueError("Normalization standard deviations must be positive")

    dataset_path = resolve_episode_path(
        args.dataset_dir, args.episode, args.episode_file
    )
    print(f"Loading episode: {dataset_path}")
    first, last, episode_len, qpos, force, actions, image_data = load_episode(
        dataset_path, args.camera_names, args.start_ts, args.num_frames)
    qpos, force, actions = take_training_slices(
        qpos, force, actions, qpos_mean.size, action_mean.size)
    offset = 1 if args.target_mode == "next" else 0
    valid_last = min(last, episode_len - offset - args.horizon_index)
    if first >= valid_last:
        raise ValueError(f"Requested range has no valid targets (episode length {episode_len})")

    model = build_model(args, device)
    normalize_image = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                            std=[0.229, 0.224, 0.225])
    predictions, targets, timestamps = [], [], []
    with torch.inference_mode():
        for ts in range(first, valid_last):
            local_ts = ts - first
            image = np.stack([image_data[index][local_ts] for index in range(len(image_data))])
            image = torch.from_numpy(image).permute(0, 3, 1, 2).float().div(255.0).unsqueeze(0)
            image = normalize_image(image).to(device)
            qpos_input = torch.from_numpy(((qpos[local_ts] - qpos_mean) / qpos_std).astype(np.float32))
            qpos_input = qpos_input.unsqueeze(0).to(device)
            force_input = torch.from_numpy(force[local_ts].astype(np.float32)).unsqueeze(0).to(device)
            output, _, _ = model(qpos_input, image, force_input, None)
            prediction = output[0, args.horizon_index].cpu().numpy() * action_std + action_mean
            target_index = ts + offset + args.horizon_index
            predictions.append(prediction)
            targets.append(actions[target_index])
            timestamps.append(ts)

    predictions_raw = np.asarray(predictions, dtype=np.float32)
    targets = np.asarray(targets)
    timestamps = np.asarray(timestamps)
    predictions, effective_window = filter_predictions(
        predictions_raw, args.filter, args.filter_window, args.filter_polyorder)
    error = predictions - targets
    mae = np.abs(error).mean()
    rmse = np.sqrt(np.square(error).mean())
    episode_label = os.path.basename(dataset_path)
    print(f"device={device}, episode={episode_label}, frames=[{first}, {valid_last}), "
          f"target_mode={args.target_mode}, horizon_index={args.horizon_index}, "
          f"filter={args.filter}(window={effective_window})")
    print(f"overall MAE={mae:.6f}, RMSE={rmse:.6f}")
    for dim, (dim_mae, dim_rmse) in enumerate(zip(np.abs(error).mean(axis=0),
                                                   np.sqrt(np.square(error).mean(axis=0)))):
        print(f"dim_{dim:02d}: MAE={dim_mae:.6f}, RMSE={dim_rmse:.6f}")

    filter_suffix = "" if args.filter == "none" else f"_{args.filter}_w{effective_window}"
    output = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.ckpt)),
        f"offline_ep{args.episode}_ts{first}_n{len(timestamps)}_"
        f"{args.target_mode}{filter_suffix}.png")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    npz_path = os.path.splitext(output)[0] + ".npz"
    np.savez(npz_path, timestamps=timestamps, prediction=predictions,
             prediction_raw=predictions_raw, target=targets, error=error,
             target_mode=args.target_mode, horizon_index=args.horizon_index,
             filter=args.filter, filter_window=effective_window,
             filter_polyorder=args.filter_polyorder)

    n_dims = predictions.shape[1]
    ncols = 4
    nrows = int(np.ceil(n_dims / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 3.2 * nrows), squeeze=False)
    for dim in range(nrows * ncols):
        axis = axes[dim // ncols][dim % ncols]
        if dim < n_dims:
            axis.plot(timestamps, targets[:, dim], label="recorded", linewidth=1.5)
            label = "predicted" if args.filter == "none" else "predicted (filtered)"
            axis.plot(timestamps, predictions[:, dim], label=label, linewidth=1.2)
            axis.set_title(f"action dim {dim}")
            axis.grid(True, alpha=0.25)
            axis.legend(fontsize=8)
        else:
            axis.axis("off")
    fig.suptitle(f"ACT offline action validation | episode {args.episode}")
    fig.supxlabel("observation timestep")
    fig.supylabel("action value")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Saved plot: {output}")
    print(f"Saved arrays: {npz_path}")


if __name__ == "__main__":
    main(parse_args())
