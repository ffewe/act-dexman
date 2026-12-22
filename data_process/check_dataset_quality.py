#!/usr/bin/env python3
"""Read-only Dexman dataset quality checker.

This version intentionally ignores all valid/freshness fields. It checks
structure, episode/frame indexes, 30 Hz timing, numeric shapes/finite values,
and optional video metadata. It never edits the dataset.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def as_int(x: Any) -> int | None:
    if isinstance(x, (list, tuple)) and len(x) == 1:
        x = x[0]
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def as_float(x: Any) -> float | None:
    if isinstance(x, (list, tuple)) and len(x) == 1:
        x = x[0]
    try:
        y = float(x)
        return y if math.isfinite(y) else None
    except (TypeError, ValueError):
        return None


class Reader:
    def __init__(self, path: Path):
        self.path = path
        self.tar = None
        self.root = ""
        self.names = []
        if path.is_file() and path.name.endswith((".tar", ".tar.gz", ".tgz")):
            self.tar = tarfile.open(path, "r:*")
            self.names = self.tar.getnames()
            infos = [x for x in self.names if x.endswith("/meta/info.json") or x == "meta/info.json"]
            if not infos:
                raise FileNotFoundError("meta/info.json not found in archive")
            self.root = infos[0][:-len("meta/info.json")]
        elif path.is_dir():
            if not (path / "meta/info.json").exists():
                candidates = list(path.glob("*/meta/info.json"))
                if not candidates:
                    raise FileNotFoundError("meta/info.json not found in directory")
                self.root = str(candidates[0].parent.parent.relative_to(path)) + "/"
        else:
            raise FileNotFoundError(path)

    def close(self):
        if self.tar:
            self.tar.close()

    def member(self, rel: str) -> str:
        return self.root + rel.lstrip("/")

    def list(self, prefix: str, suffix: str = ".parquet"):
        prefix = prefix.strip("/") + "/"
        if self.tar:
            return sorted(
                n[len(self.root):] for n in self.names
                if n.startswith(self.member(prefix)) and n.endswith(suffix)
            )
        base = self.path / self.root / prefix
        return sorted(str(p.relative_to(self.path / self.root)).replace(os.sep, "/")
                      for p in base.rglob("*") if p.is_file() and p.name.endswith(suffix))

    def bytes(self, rel: str) -> bytes:
        if self.tar:
            stream = self.tar.extractfile(self.tar.getmember(self.member(rel)))
            if stream is None:
                raise OSError(rel)
            return stream.read()
        return (self.path / self.root / rel).read_bytes()

    def json(self, rel: str):
        return json.loads(self.bytes(rel).decode("utf-8"))

    def parquet(self, rel: str, columns=None):
        return pq.read_table(pa.BufferReader(self.bytes(rel)), columns=columns)

    def copy(self, rel: str, target: Path):
        target.write_bytes(self.bytes(rel))


def problem(severity, code, message, episode=None):
    return {"severity": severity, "code": code, "message": message, "episode_index": episode}


def feature_shape(info, name):
    value = info.get("features", {}).get(name, {})
    shape = value.get("shape") if isinstance(value, dict) else None
    return tuple(int(x) for x in shape) if isinstance(shape, list) else None


def numeric_check(rows, name, expected, episode, issues):
    if name not in rows:
        issues.append(problem("error", "missing_column", f"missing {name}", episode))
        return
    array = np.asarray(rows[name])
    if expected is not None and array.ndim >= 2 and tuple(array.shape[1:]) != expected:
        issues.append(problem("error", "shape_mismatch",
                              f"{name} shape {tuple(array.shape[1:])}, expected {expected}", episode))
    try:
        finite = np.isfinite(array.astype(float)).reshape((len(array), -1)).all(axis=1)
        if not finite.all():
            issues.append(problem("error", "nonfinite_value",
                                  f"{name} has {int((~finite).sum())} rows with NaN or infinity", episode))
    except (TypeError, ValueError):
        issues.append(problem("error", "non_numeric", f"{name} is not numeric", episode))


def check_episode(ep, rows, info, fps, warn_ms, error_ms):
    issues = []
    n = len(rows.get("frame_index", []))
    result = {"episode_index": ep, "rows": n}
    if n == 0:
        return result, [problem("error", "empty_episode", "episode has no rows", ep)]

    for name in ("timestamp", "frame_index", "episode_index", "index"):
        if name not in rows:
            issues.append(problem("error", "missing_column", f"missing {name}", ep))

    if "episode_index" in rows:
        values = {as_int(x) for x in rows["episode_index"]}
        if values != {ep}:
            issues.append(problem("error", "episode_index_mismatch", f"values are {sorted(values)}", ep))

    if "frame_index" in rows:
        frame = np.asarray([as_int(x) for x in rows["frame_index"]], dtype=object)
        if any(x is None for x in frame):
            issues.append(problem("error", "frame_index_noninteger", "frame_index contains non-integers", ep))
        else:
            frame = frame.astype(np.int64)
            result.update(first_frame=int(frame[0]), last_frame=int(frame[-1]))
            jumps = int((np.diff(frame) != 1).sum())
            result["frame_index_jumps"] = jumps
            if frame[0] != 0:
                issues.append(problem("error", "frame_index_start", f"starts at {frame[0]}", ep))
            if jumps:
                issues.append(problem("error", "frame_index_jump", f"{jumps} non-unit jumps", ep))

    if "timestamp" in rows:
        ts = np.asarray([as_float(x) for x in rows["timestamp"]], dtype=float)
        if not np.isfinite(ts).all():
            issues.append(problem("error", "timestamp_nonfinite", "timestamp has NaN or infinity", ep))
        else:
            dt = np.diff(ts)
            if len(dt):
                result.update(dt_ms_median=float(np.median(dt)*1000),
                              dt_ms_p01=float(np.percentile(dt, 1)*1000),
                              dt_ms_p99=float(np.percentile(dt, 99)*1000),
                              dt_ms_min=float(dt.min()*1000),
                              dt_ms_max=float(dt.max()*1000))
                nonpositive = int((dt <= 0).sum())
                gaps_warn = int((dt > warn_ms/1000).sum())
                gaps_error = int((dt > error_ms/1000).sum())
                result.update(nonpositive_dt=nonpositive, gaps_over_warning=gaps_warn,
                              gaps_over_error=gaps_error)
                if nonpositive:
                    issues.append(problem("error", "timestamp_not_increasing",
                                          f"{nonpositive} non-positive intervals", ep))
                if gaps_error:
                    issues.append(problem("error", "large_time_gap",
                                          f"{gaps_error} intervals exceed {error_ms:g} ms", ep))
                elif gaps_warn:
                    issues.append(problem("warning", "time_gap",
                                          f"{gaps_warn} intervals exceed {warn_ms:g} ms", ep))
                duration = float(ts[-1] - ts[0])
                expected_duration = (n - 1) / fps
                result.update(duration_s=duration, expected_duration_s=expected_duration)
                if abs(duration - expected_duration) > max(0.2, expected_duration*0.02):
                    issues.append(problem("warning", "duration_mismatch",
                                          f"{duration:.3f}s versus {expected_duration:.3f}s", ep))

    if "recording.frame_monotonic_ns" in rows:
        mono = np.asarray(rows["recording.frame_monotonic_ns"]).reshape((n, -1))[:, 0]
        bad = int((np.diff(mono) <= 0).sum())
        result["monotonic_nonpositive"] = bad
        if bad:
            issues.append(problem("error", "monotonic_clock_not_increasing",
                                  f"{bad} non-positive intervals", ep))

    for name in ("observation.state", "action", "observation.wrench_raw",
                 "observation.wrench_compensated"):
        numeric_check(rows, name, feature_shape(info, name), ep, issues)
    result["status"] = "error" if any(x["severity"] == "error" for x in issues) else (
        "warning" if issues else "pass")
    result["issue_count"] = len(issues)
    return result, issues


def fraction(value):
    try:
        if "/" in value:
            a, b = value.split("/", 1)
            return float(a) / float(b)
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def check_video(reader, rel, expected_frames, expected_fps, expected_shape, ep):
    issues = []
    result = {"path": rel, "expected_frames": expected_frames}
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return result, [problem("warning", "ffprobe_missing", "ffprobe unavailable", ep)]
    with tempfile.TemporaryDirectory(prefix="dexman_quality_") as tmp:
        path = Path(tmp) / "video.mp4"
        try:
            reader.copy(rel, path)
            cmd = [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                   "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_read_frames",
                   "-show_entries", "format=duration", "-of", "json", str(path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode:
                return result, [problem("error", "video_probe_error", proc.stderr.strip(), ep)]
            payload = json.loads(proc.stdout)
            stream = payload.get("streams", [{}])[0]
            width, height = int(stream.get("width", 0)), int(stream.get("height", 0))
            count = int(stream.get("nb_read_frames", 0))
            video_fps = fraction(str(stream.get("avg_frame_rate", "")))
            result.update(codec=stream.get("codec_name"), width=width, height=height,
                          frames=count, fps=video_fps)
            if expected_shape and (height, width) != (expected_shape[0], expected_shape[1]):
                issues.append(problem("error", "video_resolution_mismatch",
                                      f"{width}x{height}, expected {expected_shape[1]}x{expected_shape[0]}", ep))
            if count != expected_frames:
                issues.append(problem("error", "video_frame_count_mismatch",
                                      f"{count} frames versus {expected_frames} Parquet rows", ep))
            if video_fps is not None and abs(video_fps - expected_fps) > 0.5:
                issues.append(problem("warning", "video_fps_mismatch",
                                      f"{video_fps:g} fps versus {expected_fps:g}", ep))
        except Exception as exc:
            issues.append(problem("error", "video_check_exception", f"{type(exc).__name__}: {exc}", ep))
    return result, issues


def markdown(report):
    s = report["summary"]
    lines = ["# Dexman 数据质量检查报告", "",
             f"- 数据集：{report['dataset']}",
             f"- 检查时间：{report['checked_at_utc']}",
             f"- 频率：{report['fps']:g} Hz",
             "- 本次检查不使用 valid 或 fresh 字段。",
             "", "## 总结", "",
             f"- episode 数量：{s['episode_count']}",
             f"- 总帧数：{s['total_rows']}",
             f"- 通过：{s['pass']}",
             f"- 警告：{s['warning']}",
             f"- 错误：{s['error']}", "",
             "## Episode 结果", "",
             "| Episode | 帧数 | 状态 | 中位间隔 ms | 最大间隔 ms | 问题数 |",
             "|---:|---:|---|---:|---:|---:|"]
    for e in report["episodes"]:
        lines.append(f"| {e.get('episode_index','')} | {e.get('rows','')} | "
                     f"{e.get('status','')} | {e.get('dt_ms_median','')} | "
                     f"{e.get('dt_ms_max','')} | {e.get('issue_count',0)} |")
    lines += ["", "## 问题明细", ""]
    if not report["issues"]:
        lines.append("未发现问题。")
    else:
        lines += ["| Episode | 级别 | 代码 | 说明 |", "|---:|---|---|---|"]
        for p in report["issues"]:
            lines.append(f"| {p.get('episode_index','')} | {p['severity']} | "
                         f"{p['code']} | {p['message']} |")
    return "\n".join(lines) + "\n"


def write_reports(report, out):
    out.mkdir(parents=True, exist_ok=True)
    (out/"data_quality_report.md").write_text(markdown(report), encoding="utf-8")
    (out/"data_quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["episode_index", "rows", "status", "dt_ms_median", "dt_ms_p01",
              "dt_ms_p99", "dt_ms_min", "dt_ms_max", "frame_index_jumps",
              "nonpositive_dt", "gaps_over_warning", "gaps_over_error",
              "duration_s", "issue_count"]
    with (out/"data_quality_episodes.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["episodes"])


def main():
    ap = argparse.ArgumentParser(description="Read-only Dexman dataset quality checker")
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--gap-warning-ms", type=float, default=50.0)
    ap.add_argument("--gap-error-ms", type=float, default=100.0)
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()
    report = {
        "dataset": str(args.dataset),
        "checked_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "fps": args.fps, "rules": {"uses_valid_fields": False},
        "summary": {"episode_count": 0, "total_rows": 0, "pass": 0, "warning": 0, "error": 0},
        "episodes": [], "issues": [], "videos": []
    }
    reader = None
    try:
        reader = Reader(args.dataset)
        info = reader.json("meta/info.json")
        report["info"] = {"declared_fps": info.get("fps"),
                          "codebase_version": info.get("codebase_version")}
        meta_files = reader.list("meta/episodes")
        data_files = reader.list("data")
        if not meta_files:
            report["issues"].append(problem("error", "missing_episode_metadata", "no episode metadata"))
        if not data_files:
            report["issues"].append(problem("error", "missing_data", "no data Parquet files"))
        meta = {}
        for rel in meta_files:
            for row in reader.parquet(rel).to_pylist():
                ep = as_int(row.get("episode_index"))
                if ep is None:
                    report["issues"].append(problem("error", "episode_metadata_missing_index", rel))
                elif ep in meta:
                    report["issues"].append(problem("error", "duplicate_episode_metadata", rel, ep))
                else:
                    meta[ep] = row

        columns = ["timestamp", "frame_index", "episode_index", "index",
                   "observation.state", "action", "observation.wrench_raw",
                   "observation.wrench_compensated", "recording.frame_monotonic_ns"]
        data = {}
        for rel in data_files:
            schema = reader.parquet(rel).schema
            present = set(schema.names)
            selected = [x for x in columns if x in present]
            for missing in [x for x in columns if x not in present]:
                report["issues"].append(problem("error", "missing_data_column", f"{rel}: {missing}"))
            rows = reader.parquet(rel, selected).to_pydict()
            if "episode_index" not in rows:
                continue
            ep_values = [as_int(x) for x in rows["episode_index"]]
            for ep in sorted({x for x in ep_values if x is not None}):
                mask = [x == ep for x in ep_values]
                split = {k: [v for v, keep in zip(vals, mask) if keep]
                         for k, vals in rows.items()}
                if ep in data:
                    report["issues"].append(problem("error", "duplicate_episode_data", rel, ep))
                else:
                    data[ep] = split

        video_features = [(n, v) for n, v in info.get("features", {}).items()
                          if isinstance(v, dict) and v.get("dtype") == "video"]
        for ep in sorted(set(meta) | set(data)):
            if ep not in meta:
                report["issues"].append(problem("error", "missing_episode_metadata", "data only", ep))
                continue
            if ep not in data:
                report["issues"].append(problem("error", "missing_episode_data", "metadata only", ep))
                continue
            result, issues = check_episode(ep, data[ep], info, args.fps,
                                           args.gap_warning_ms, args.gap_error_ms)
            length = as_int(meta[ep].get("length"))
            if length is not None and length != result["rows"]:
                issues.append(problem("error", "episode_length_mismatch",
                                      f"metadata {length} versus {result['rows']}", ep))
            if not args.skip_video:
                for name, feature in video_features:
                    fi = as_int(meta[ep].get(f"videos/{name}/file_index"))
                    ci = as_int(meta[ep].get(f"videos/{name}/chunk_index")) or 0
                    if fi is None:
                        issues.append(problem("warning", "missing_video_index", name, ep))
                        continue
                    rel = f"videos/{name}/chunk-{ci:03d}/file-{fi:03d}.mp4"
                    vr, vi = check_video(reader, rel, result["rows"], args.fps,
                                         tuple(feature.get("shape", [])), ep)
                    report["videos"].append({"episode_index": ep, "feature": name, **vr})
                    issues.extend(vi)
            result["issue_count"] = len(issues)
            result["status"] = "error" if any(x["severity"] == "error" for x in issues) else ("warning" if issues else "pass")
            report["episodes"].append(result)
            report["issues"].extend(issues)
        report["summary"]["episode_count"] = len(report["episodes"])
        report["summary"]["total_rows"] = sum(x.get("rows", 0) for x in report["episodes"])
        for e in report["episodes"]:
            report["summary"][e["status"]] += 1
    except Exception as exc:
        report["issues"].append(problem("error", "checker_exception", f"{type(exc).__name__}: {exc}"))
    finally:
        if reader:
            reader.close()
    if args.output_dir:
        write_reports(report, args.output_dir)
        print(f"reports written to {args.output_dir}")
    else:
        print(markdown(report))
    return 1 if report["summary"]["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

