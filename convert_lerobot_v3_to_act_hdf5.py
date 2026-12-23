#!/usr/bin/env python3
"""Convert a Dexman LeRobot v3 dataset to ACT-compatible HDF5 episodes.

Keep every frame regardless of clutch or validity flags. For each arm, use
measured joints for the initial run of all-zero targets before its first
nonzero target. Later commands and both hand closures are preserved.
Source columns whose names contain ``valid`` are omitted from the output.

The input can be the hand-opening tar archive. That archive already contains
the normal LeRobot columns plus ``observation.hand_closure`` and
``action.hand_closure``. Each output episode contains the ACT-compatible
datasets expected by act-dexman and a ``raw`` group with the remaining source
columns.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import tarfile
from pathlib import Path
from typing import Any, Iterable

import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import av


PARQUET_RE = re.compile(
    r"(?P<root>.+?)/data/chunk-(?P<chunk>\d{3})/file-(?P<file>\d{3})\.parquet$"
)
VIDEO_RE = re.compile(
    r"(?P<root>.+?)/videos/observation\.images\.scene/"
    r"chunk-(?P<chunk>\d{3})/file-(?P<file>\d{3})\.mp4$"
)

QPOS_LAYOUT = [
    "right_arm_joint_1",
    "right_arm_joint_2",
    "right_arm_joint_3",
    "right_arm_joint_4",
    "right_arm_joint_5",
    "right_arm_joint_6",
    "right_arm_joint_7",
    "right_hand_closure",
    "left_arm_joint_1",
    "left_arm_joint_2",
    "left_arm_joint_3",
    "left_arm_joint_4",
    "left_arm_joint_5",
    "left_arm_joint_6",
    "left_arm_joint_7",
    "left_hand_closure",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "/Volume/DexmanData/alignment/"
            "lerobot_20261220T095509_a80e4061_peg_in_hole_100_hand_opening.tar.gz"
        ),
        help="LeRobot dataset directory or hand-opening .tar.gz archive",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "/Volume/DexmanData/alignment/"
            "act_hdf5_lerobot_20261220T095509_a80e4061_peg_in_hole_100"
        ),
        help="Output directory containing episode_XXXX.hdf5 and videos/",
    )
    parser.add_argument("--start", type=int, default=0, help="First episode index")
    parser.add_argument("--count", type=int, default=None, help="Number of episodes")
    parser.add_argument(
        "--image-width", type=int, default=640, help="Training image width"
    )
    parser.add_argument(
        "--image-height", type=int, default=480, help="Training image height"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing output episodes"
    )
    return parser.parse_args()


def tar_member_bytes(archive: tarfile.TarFile, name: str) -> bytes:
    member = archive.getmember(name)
    handle = archive.extractfile(member)
    if handle is None:
        raise FileNotFoundError(name)
    with handle:
        return handle.read()


def load_json_from_tar(archive: tarfile.TarFile, name: str) -> Any:
    return json.loads(tar_member_bytes(archive, name).decode("utf-8"))


def discover_archive(archive: tarfile.TarFile) -> tuple[str, dict[tuple[int, int], str], dict[tuple[int, int], str]]:
    parquet_members: dict[tuple[int, int], str] = {}
    video_members: dict[tuple[int, int], str] = {}
    roots: set[str] = set()
    for member in archive.getnames():
        match = PARQUET_RE.match(member)
        if match:
            chunk = int(match.group("chunk"))
            file_index = int(match.group("file"))
            parquet_members[(chunk, file_index)] = member
            roots.add(match.group("root"))
            continue
        match = VIDEO_RE.match(member)
        if match:
            chunk = int(match.group("chunk"))
            file_index = int(match.group("file"))
            video_members[(chunk, file_index)] = member
            roots.add(match.group("root"))
    if len(roots) != 1:
        raise RuntimeError(f"expected one dataset root in archive, found {sorted(roots)}")
    if not parquet_members:
        raise RuntimeError("archive contains no parquet data files")
    if not video_members:
        raise RuntimeError("archive contains no scene videos")
    return next(iter(roots)), parquet_members, video_members


def arrow_numpy_type(arrow_type: pa.DataType) -> np.dtype:
    if pa.types.is_float32(arrow_type):
        return np.dtype(np.float32)
    if pa.types.is_float64(arrow_type):
        return np.dtype(np.float64)
    if pa.types.is_int8(arrow_type):
        return np.dtype(np.int8)
    if pa.types.is_int16(arrow_type):
        return np.dtype(np.int16)
    if pa.types.is_int32(arrow_type):
        return np.dtype(np.int32)
    if pa.types.is_int64(arrow_type):
        return np.dtype(np.int64)
    if pa.types.is_uint8(arrow_type):
        return np.dtype(np.uint8)
    if pa.types.is_uint16(arrow_type):
        return np.dtype(np.uint16)
    if pa.types.is_uint32(arrow_type):
        return np.dtype(np.uint32)
    if pa.types.is_uint64(arrow_type):
        return np.dtype(np.uint64)
    if pa.types.is_boolean(arrow_type):
        return np.dtype(np.bool_)
    if pa.types.is_list(arrow_type) or pa.types.is_fixed_size_list(arrow_type):
        return arrow_numpy_type(arrow_type.value_type)
    raise TypeError(f"unsupported Arrow type {arrow_type}")


def column_array(table: pa.Table, name: str) -> np.ndarray:
    field = table.schema.field(name)
    values = table[name].to_pylist()
    dtype = arrow_numpy_type(field.type)
    array = np.asarray(values, dtype=dtype)
    if array.dtype == object:
        raise TypeError(f"column {name} is ragged and cannot be stored as a dense HDF5 array")
    return array


def require_column(table: pa.Table, name: str) -> np.ndarray:
    if name not in table.column_names:
        raise KeyError(f"missing required source column {name}")
    return column_array(table, name)


def write_dataset(group: h5py.Group, name: str, data: np.ndarray, *, compression: str | None = "gzip") -> None:
    if data.dtype.kind in "OUS":
        raise TypeError(f"cannot write object/string array as numeric dataset {name}")
    kwargs: dict[str, Any] = {}
    if compression and data.size:
        kwargs["compression"] = compression
        if compression == "gzip":
            kwargs["compression_opts"] = 1
    group.create_dataset(name, data=data, **kwargs)


def hand_closure_velocity(closure: np.ndarray, fps: float) -> np.ndarray:
    if len(closure) == 1:
        return np.zeros_like(closure, dtype=np.float32)
    return np.gradient(closure.astype(np.float32), 1.0 / fps, axis=0).astype(np.float32)


def resize_letterbox(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    source_height, source_width = frame.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    result = np.zeros((height, width, 3), dtype=np.uint8)
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    result[top:top + resized_height, left:left + resized_width] = resized
    return result


def decode_training_images(video_bytes: bytes, frame_count: int, width: int, height: int) -> Iterable[np.ndarray]:
    with av.open(io.BytesIO(video_bytes), mode="r") as container:
        stream = container.streams.video[0]
        source_width = stream.width
        source_height = stream.height
        for index, frame in enumerate(container.decode(stream)):
            if index >= frame_count:
                break
            rgb = frame.to_ndarray(format="rgb24")
            if rgb.shape[1] != source_width or rgb.shape[0] != source_height:
                raise RuntimeError(f"unexpected decoded frame shape {rgb.shape}")
            yield resize_letterbox(rgb, width, height)


def arm_targets_with_initial_hold(targets: np.ndarray, measured: np.ndarray) -> tuple[np.ndarray, int]:
    """Treat only the leading all-zero 7D vectors as uninitialized commands."""
    nonzero = np.flatnonzero(np.any(targets != 0, axis=1))
    count = int(nonzero[0]) if nonzero.size else len(targets)
    result = targets.copy()
    result[:count] = measured[:count]
    return result, count


def make_hdf5_episode(
    table: pa.Table,
    video_bytes: bytes,
    episode_index: int,
    trajectory: dict[str, Any],
    output_path: Path,
    video_output_path: Path,
    source_info: dict[str, Any],
    width: int,
    height: int,
) -> None:
    required = [
        "observation.state",
        "action",
        "observation.hand_closure",
        "action.hand_closure",
        "observation.wrench_raw",
        "observation.wrench_compensated",
        "observation.raw.left_arm.actual_joint_velocity_rad_s",
        "observation.raw.right_arm.actual_joint_velocity_rad_s",
        "timestamp",
    ]
    for name in required:
        if name not in table.column_names:
            raise KeyError(f"episode {episode_index}: missing {name}")

    state = require_column(table, "observation.state").astype(np.float32)
    source_action = require_column(table, "action").astype(np.float32)
    observation_closure = require_column(table, "observation.hand_closure").astype(np.float32)
    action_closure = require_column(table, "action.hand_closure").astype(np.float32)
    if state.shape[1] != 46 or source_action.shape[1] != 40:
        raise ValueError(f"episode {episode_index}: unexpected state/action shapes {state.shape} {source_action.shape}")
    if observation_closure.shape[1] != 2 or action_closure.shape[1] != 2:
        raise ValueError(f"episode {episode_index}: hand closure must be [N,2]")

    right_state = state[:, 7:14]
    left_state = state[:, 0:7]
    right_action, right_hold = arm_targets_with_initial_hold(source_action[:, 7:14], right_state)
    left_action, left_hold = arm_targets_with_initial_hold(source_action[:, 0:7], left_state)
    action = np.concatenate(
        [right_action, action_closure[:, 1:2], left_action, action_closure[:, 0:1]], axis=1
    ).astype(np.float32)
    qpos = np.concatenate(
        [right_state, observation_closure[:, 1:2], left_state, observation_closure[:, 0:1]], axis=1
    ).astype(np.float32)

    right_qvel = require_column(
        table, "observation.raw.right_arm.actual_joint_velocity_rad_s"
    ).astype(np.float32)
    left_qvel = require_column(
        table, "observation.raw.left_arm.actual_joint_velocity_rad_s"
    ).astype(np.float32)
    right_hand_qvel = hand_closure_velocity(observation_closure[:, 1:2], float(source_info.get("fps", 30.0)))
    left_hand_qvel = hand_closure_velocity(observation_closure[:, 0:1], float(source_info.get("fps", 30.0)))
    qvel = np.concatenate([right_qvel, right_hand_qvel, left_qvel, left_hand_qvel], axis=1).astype(np.float32)

    frame_count = len(table)
    video_output_path.parent.mkdir(parents=True, exist_ok=True)
    video_output_path.write_bytes(video_bytes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".partial")
    if temp_path.exists():
        temp_path.unlink()
    with h5py.File(temp_path, "w") as root:
        root.attrs["sim"] = False
        root.attrs["control_hz"] = float(source_info.get("fps", 30.0))
        root.attrs["episode_length"] = int(frame_count)
        root.attrs["qpos_dim"] = 16
        root.attrs["action_dim"] = 16
        root.attrs["qpos_layout"] = json.dumps(QPOS_LAYOUT, ensure_ascii=False)
        root.attrs["action_layout"] = json.dumps(QPOS_LAYOUT, ensure_ascii=False)
        root.attrs["image_encoding"] = "rgb"
        root.attrs["image_height"] = int(height)
        root.attrs["image_width"] = int(width)
        root.attrs["source_image_height"] = 720
        root.attrs["source_image_width"] = 1280
        root.attrs["image_resize_method"] = "area_then_letterbox_no_crop"
        root.attrs["source_video_path"] = str(video_output_path.name)
        root.attrs["source_episode_index"] = int(episode_index)
        root.attrs["source_trajectory_id"] = str(trajectory.get("trajectory_id", ""))
        root.attrs["camera"] = "ZED"
        root.attrs["camera_role"] = "scene"
        root.attrs["vr_device"] = "Pico4"
        root.attrs["impedance_mode"] = "Joint"
        for index, stiffness in enumerate((400, 400, 400, 200, 200, 200, 200), start=1):
            root.attrs[f"stiffness_j{index}_nm"] = stiffness
        root.attrs["valid_fields_omitted"] = True
        root.attrs["right_arm_initial_hold_frames"] = right_hold
        root.attrs["left_arm_initial_hold_frames"] = left_hold

        write_dataset(root, "action", action)
        write_dataset(root, "timestamp", require_column(table, "timestamp"))

        observations = root.create_group("observations")
        write_dataset(observations, "qpos", qpos)
        write_dataset(observations, "qvel", qvel)
        write_dataset(observations, "force", require_column(table, "observation.wrench_raw"))
        write_dataset(observations, "contact_force", require_column(table, "observation.wrench_compensated"))

        images = observations.create_group("images")
        image_dataset = images.create_dataset(
            "color",
            shape=(frame_count, height, width, 3),
            dtype=np.uint8,
            chunks=(1, height, width, 3),
            compression="lzf",
        )
        decoded = 0
        for decoded, image in enumerate(decode_training_images(video_bytes, frame_count, width, height), start=1):
            image_dataset[decoded - 1] = image
        if decoded != frame_count:
            raise RuntimeError(
                f"episode {episode_index}: video has {decoded} decodable frames, expected {frame_count}"
            )

        raw = root.create_group("raw")
        for name in table.column_names:
            if "valid" in name.lower():
                continue
            if name in {"observation.state", "action", "observation.hand_closure", "action.hand_closure", "timestamp"}:
                continue
            values = column_array(table, name)
            write_dataset(raw, name, values)

        metadata = root.create_group("metadata")
        metadata.create_dataset(
            "source_info_json",
            data=json.dumps(source_info, ensure_ascii=False).encode("utf-8"),
        )
        metadata.create_dataset(
            "source_episode_json",
            data=json.dumps(trajectory, ensure_ascii=False).encode("utf-8"),
        )

    temp_path.replace(output_path)


def convert_archive(args: argparse.Namespace) -> None:
    if args.input.is_dir():
        raise NotImplementedError("directory input is not implemented yet, use the hand-opening tar.gz archive")
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.input, mode="r:gz") as archive:
        root_name, parquet_members, video_members = discover_archive(archive)
        info = load_json_from_tar(archive, f"{root_name}/meta/info.json")
        episodes = load_json_from_tar(archive, f"{root_name}/meta/dexman_episodes.json")
        episode_keys = sorted(parquet_members)
        selected = [key for key in episode_keys if key[1] >= args.start]
        if args.count is not None:
            selected = selected[: args.count]
        if not selected:
            raise RuntimeError("no episodes selected")

        for ordinal, (chunk, file_index) in enumerate(selected):
            episode_index = file_index
            if episode_index >= len(episodes):
                raise RuntimeError(f"episode index {episode_index} missing from dexman_episodes.json")
            parquet_name = parquet_members[(chunk, file_index)]
            video_name = video_members.get((chunk, file_index))
            if video_name is None:
                raise RuntimeError(f"missing scene video for chunk={chunk}, file={file_index}")
            table = pq.read_table(io.BytesIO(tar_member_bytes(archive, parquet_name)))
            video_bytes = tar_member_bytes(archive, video_name)
            output_path = args.output / f"episode_{episode_index + 1:04d}.hdf5"
            video_output_path = args.output / "videos" / f"episode_{episode_index + 1:04d}.mp4"
            if output_path.exists() and not args.overwrite:
                raise FileExistsError(f"output exists, use --overwrite: {output_path}")
            print(f"converting episode {episode_index} rows={len(table)} -> {output_path}", flush=True)
            make_hdf5_episode(
                table=table,
                video_bytes=video_bytes,
                episode_index=episode_index,
                trajectory=episodes[episode_index],
                output_path=output_path,
                video_output_path=video_output_path,
                source_info=info,
                width=args.image_width,
                height=args.image_height,
            )
            print(f"saved episode {episode_index}", flush=True)

    manifest = {
        "source": str(args.input),
        "output": str(args.output),
        "image_width": args.image_width,
        "image_height": args.image_height,
        "image_resize_method": "area_then_letterbox_no_crop",
        "valid_fields_omitted": True,
        "initial_zero_arm_targets": "use_same_frame_measured_joints_per_arm",
        "qpos_layout": QPOS_LAYOUT,
        "episodes_converted": len(selected),
    }
    (args.output / "conversion_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"converted {len(selected)} episode(s) to {args.output}")


def main() -> None:
    args = parse_args()
    if args.start < 0:
        raise SystemExit("--start must be non-negative")
    if args.count is not None and args.count <= 0:
        raise SystemExit("--count must be positive")
    if args.image_width <= 0 or args.image_height <= 0:
        raise SystemExit("image dimensions must be positive")
    convert_archive(args)


if __name__ == "__main__":
    main()
