#!/usr/bin/env python3
"""Add 0-1 hand-closure features to a Dexman LeRobot dataset.

The source dataset is never modified. An output directory or archive is
required. The mapping follows configs/controller_hand_grasp.yaml:
index/middle/ring joint2 and thumb joint3 are the dynamic trigger joints.

Outputs (ordered [left, right], dtype float32):
  - observation.hand_closure: from observation.raw.{side}_hand.actual_logical_rad
    (or observation.state fallback)
  - action.hand_closure: from action (13 active joints per hand), if `action` exists

Semantics match controller_hand_grasp.yaml trigger convention:
  0.0 = open (trigger released)
  1.0 = closed (trigger fully pressed)
The four normalized dynamic joint values are averaged per hand.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


LOGICAL_JOINT_NAMES = tuple(
    f"{finger}_joint{joint}"
    for finger in ("index", "middle", "ring", "thumb")
    for joint in range(1, 5)
)
ACTIVE_JOINT_NAMES = tuple(
    f"{finger}_joint{joint}"
    for finger in ("index", "middle", "ring", "thumb")
    for joint in range(1, 4 if finger != "thumb" else 5)
)
SDK_LIMITS_RAD = {
    1: (-math.radians(20.0), math.radians(20.0)),
    2: (0.0, math.radians(90.0)),
    3: (0.0, math.radians(90.0)),
    4: (0.0, math.radians(90.0)),
}
RAW_FIELDS = {
    "left": "observation.raw.left_hand.actual_logical_rad",
    "right": "observation.raw.right_hand.actual_logical_rad",
}
RANGE_PATTERN = re.compile(
    r"^\s*(min|max|[+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*-\s*(min|max|[+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*$"
)


def find_dataset_root(path: Path) -> Path:
    if (path / "meta" / "info.json").exists():
        return path
    candidates = list(path.glob("*/meta/info.json"))
    if len(candidates) == 1:
        return candidates[0].parent.parent
    raise FileNotFoundError(f"cannot find dataset root under {path}")


def _resolve_endpoint_token(token: Any, joint_name: str) -> float:
    joint = int(joint_name.rsplit("joint", 1)[1])
    if isinstance(token, str):
        text = token.strip().lower()
        if text == "min":
            return SDK_LIMITS_RAD[joint][0]
        if text == "max":
            return SDK_LIMITS_RAD[joint][1]
        return float(text)
    if isinstance(token, (int, float)) and not isinstance(token, bool):
        return float(token)
    raise ValueError(f"invalid endpoint {token!r} for {joint_name}")


def parse_endpoint(value: Any, joint_name: str) -> tuple[float, float] | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        try:
            float(text)
            return None
        except ValueError:
            pass
        match = RANGE_PATTERN.match(text)
        if match:
            open_tok, close_tok = match.group(1), match.group(2)
            return (
                _resolve_endpoint_token(open_tok, joint_name),
                _resolve_endpoint_token(close_tok, joint_name),
            )
        raise ValueError(f"invalid joint spec {value!r} for {joint_name}")
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (
            _resolve_endpoint_token(value[0], joint_name),
            _resolve_endpoint_token(value[1], joint_name),
        )
    raise ValueError(f"unsupported joint spec {value!r} for {joint_name}")


def load_dynamic_mapping(config_path: Path) -> dict[str, list[dict[str, Any]]]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    hands = config.get("hands", {})
    mapping: dict[str, list[dict[str, Any]]] = {}
    for side in ("left", "right"):
        entries = []
        for full_name, spec in (hands.get(side, {}) or {}).items():
            prefix = f"{side}_"
            if not full_name.startswith(prefix):
                continue
            logical_name = full_name[len(prefix):]
            if logical_name not in LOGICAL_JOINT_NAMES:
                raise ValueError(f"unknown joint in config: {full_name}")
            endpoints = parse_endpoint(spec, logical_name)
            if endpoints is None:
                continue
            open_value, close_value = endpoints
            if not math.isfinite(open_value) or not math.isfinite(close_value):
                raise ValueError(f"non-finite mapping for {full_name}")
            if open_value == close_value:
                raise ValueError(f"zero mapping range for {full_name}")
            entries.append({
                "name": logical_name,
                "logical_index": LOGICAL_JOINT_NAMES.index(logical_name),
                "active_index": (
                    ACTIVE_JOINT_NAMES.index(logical_name)
                    if logical_name in ACTIVE_JOINT_NAMES
                    else None
                ),
                "open": open_value,
                "close": close_value,
            })
        if not entries:
            raise ValueError(f"no dynamic 0-1 mapping found for {side}")
        mapping[side] = entries
    return mapping


def read_obs_hand_angles(table: pa.Table, side: str) -> np.ndarray:
    raw_name = RAW_FIELDS[side]
    names = set(table.schema.names)
    if raw_name in names:
        values = np.asarray(table[raw_name].to_pylist(), dtype=np.float32)
    elif "observation.state" in names:
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        offset = 14 if side == "left" else 30
        values = state[:, offset:offset + 16]
    else:
        raise KeyError(f"no hand angle field available for {side}")
    if values.ndim != 2 or values.shape[1] != 16:
        raise ValueError(f"{side} observation hand angles have shape {values.shape}, expected (N, 16)")
    return values


def read_action_hand_angles(table: pa.Table, side: str) -> np.ndarray:
    if "action" not in table.schema.names:
        raise KeyError("action column not found")
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    if action.ndim != 2 or action.shape[1] < 40:
        raise ValueError(f"action has shape {action.shape}, expected (N, >=40)")
    offset = 14 if side == "left" else 27
    return action[:, offset:offset + 13]


def compute_closure(
    angles_by_side: dict[str, np.ndarray],
    mapping: dict[str, list[dict[str, Any]]],
    index_key: str,
) -> np.ndarray:
    per_side = []
    for side in ("left", "right"):
        angles = angles_by_side[side]
        normalized = []
        for entry in mapping[side]:
            idx = entry[index_key]
            if idx is None:
                raise ValueError(f"joint {entry['name']} has no {index_key}")
            col = angles[:, idx]
            if not np.isfinite(col).all():
                raise ValueError(f"non-finite angle values in {side} {entry['name']} ({index_key})")
            values = (col - entry["open"]) / (entry["close"] - entry["open"])
            normalized.append(np.clip(values, 0.0, 1.0))
        per_side.append(np.mean(np.stack(normalized, axis=1), axis=1))
    return np.stack(per_side, axis=1).astype(np.float32)


def add_features_to_parquet(
    path: Path,
    mapping: dict[str, list[dict[str, Any]]],
    obs_field_name: str,
    action_field_name: str | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    table = pq.read_table(path)
    names = set(table.schema.names)
    if obs_field_name in names:
        raise ValueError(f"{path} already contains {obs_field_name}")

    obs_angles = {side: read_obs_hand_angles(table, side) for side in ("left", "right")}
    obs_closure = compute_closure(obs_angles, mapping, "logical_index")
    table = table.append_column(
        obs_field_name,
        pa.array(obs_closure.tolist(), type=pa.list_(pa.float32())),
    )

    action_closure: np.ndarray | None = None
    if action_field_name and "action" in names:
        if action_field_name in names:
            raise ValueError(f"{path} already contains {action_field_name}")
        action_angles = {side: read_action_hand_angles(table, side) for side in ("left", "right")}
        action_closure = compute_closure(action_angles, mapping, "active_index")
        table = table.append_column(
            action_field_name,
            pa.array(action_closure.tolist(), type=pa.list_(pa.float32())),
        )

    pq.write_table(table, path)
    return obs_closure, action_closure


def stats_for(values: np.ndarray) -> dict[str, list[float | int]]:
    return {
        "min": values.min(axis=0).astype(float).tolist(),
        "max": values.max(axis=0).astype(float).tolist(),
        "mean": values.mean(axis=0).astype(float).tolist(),
        "std": values.std(axis=0).astype(float).tolist(),
        "count": [int(values.shape[0])] * values.shape[1],
        "q01": np.quantile(values, 0.01, axis=0).astype(float).tolist(),
        "q10": np.quantile(values, 0.10, axis=0).astype(float).tolist(),
        "q50": np.quantile(values, 0.50, axis=0).astype(float).tolist(),
        "q90": np.quantile(values, 0.90, axis=0).astype(float).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).astype(float).tolist(),
    }


def stage_input(source: Path, temp_root: Path) -> tuple[Path, str | None]:
    if source.is_dir():
        source_root = find_dataset_root(source)
        staged = temp_root / source_root.name
        shutil.copytree(source_root, staged)
        return staged, staged.name
    if not source.is_file() or not source.name.endswith((".tar", ".tar.gz", ".tgz")):
        raise ValueError("input must be a dataset directory or tar archive")
    extract_root = temp_root / "extracted"
    extract_root.mkdir()
    with tarfile.open(source, "r:*") as archive:
        archive.extractall(extract_root)
    staged = find_dataset_root(extract_root)
    return staged, staged.name


def package_output(staged: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    if output.name.endswith((".tar.gz", ".tgz", ".tar")):
        output.parent.mkdir(parents=True, exist_ok=True)
        mode = "w:gz" if output.name.endswith((".tar.gz", ".tgz")) else "w"
        with tarfile.open(output, mode) as archive:
            archive.add(staged, arcname=staged.name)
    else:
        shutil.copytree(staged, output)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Add 0-1 hand_closure features (0=open, 1=closed) without modifying the source dataset"
    )
    parser.add_argument("input_dataset", type=Path)
    parser.add_argument("output_dataset", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("~/Dexman_Lerobot/configs/controller_hand_grasp.yaml").expanduser(),
    )
    parser.add_argument("--field-name", default="observation.hand_closure")
    parser.add_argument(
        "--action-field-name",
        default="action.hand_closure",
        help="Action closure field name (pass empty string to skip)",
    )
    args = parser.parse_args()

    source = args.input_dataset.expanduser().resolve()
    output = args.output_dataset.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    action_field_name = args.action_field_name.strip() or None
    if source == output:
        raise ValueError("output_dataset must differ from input_dataset")
    mapping = load_dynamic_mapping(config_path)

    with tempfile.TemporaryDirectory(prefix="dexman_hand_closure_") as temp:
        staged, _ = stage_input(source, Path(temp))
        data_files = sorted((staged / "data").rglob("*.parquet"))
        if not data_files:
            raise FileNotFoundError("no data Parquet files found")

        all_obs = []
        all_action = []
        for path in data_files:
            obs_val, act_val = add_features_to_parquet(
                path, mapping, args.field_name, action_field_name
            )
            all_obs.append(obs_val)
            if act_val is not None:
                all_action.append(act_val)

        combined_obs = np.concatenate(all_obs, axis=0)
        combined_action = np.concatenate(all_action, axis=0) if all_action else None

        info_path = staged / "meta" / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        features = info.setdefault("features", {})
        if args.field_name in features:
            raise ValueError(f"info.json already contains {args.field_name}")
        features[args.field_name] = {
            "dtype": "float32",
            "shape": [2],
            "names": ["left", "right"],
        }
        if combined_action is not None and action_field_name:
            if action_field_name in features:
                raise ValueError(f"info.json already contains {action_field_name}")
            features[action_field_name] = {
                "dtype": "float32",
                "shape": [2],
                "names": ["left", "right"],
            }
        info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        stats_path = staged / "meta" / "stats.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        stats[args.field_name] = stats_for(combined_obs)
        if combined_action is not None and action_field_name:
            stats[action_field_name] = stats_for(combined_action)
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        mapping_meta = {
            "observation_field": args.field_name,
            "action_field": action_field_name if combined_action is not None else None,
            "semantics": "0=open, 1=closed",
            "aggregation": "mean of normalized dynamic trigger joints",
            "observation_source": "observation.raw.{left|right}_hand.actual_logical_rad",
            "action_source": "action[14:27], action[27:40] (13 active joints per hand)",
            "config": str(config_path),
            "joints": mapping,
        }
        (staged / "meta" / "hand_closure_mapping.json").write_text(
            json.dumps(mapping_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        package_output(staged, output)

    print(f"created: {output}")
    print(f"observation field: {args.field_name}, shape=(2,), order=[left, right]")
    if combined_action is not None and action_field_name:
        print(f"action field: {action_field_name}, shape=(2,), order=[left, right]")
    print("semantics: 0=open, 1=closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())