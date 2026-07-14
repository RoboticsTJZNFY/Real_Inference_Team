#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将分散的 HDF5 轨迹（每个 episode 一个文件）转换为 Diffusion Policy
真实机器人数据的原始格式：
    output_root/
      replay_buffer.zarr/
      videos/<episode_idx>/<camera_idx>.mp4

脚本假设 HDF5 中包含以下常见字段：
    action                 -> (T, Da)
    observations/qpos      -> (T, Dq)
    observations/qvel      -> (T, Dq)
    observations/effort    -> (T, Dq)  (可选)
    observations/images/<camera_name> -> (T, H, W, 3)

缺失的字段（如 EEF 位姿）会被忽略，仅保留所选的关节相关数据。

运行示例：
    python convert_hdf5_to_replay_buffer.py \
        --input-dir Data_transfer/hdf5_origianl \
        --output-dir Data_transfer/output/PickKun_10hz \
        --source-frequency 30.0 \
        --frequency 10.0 \
        --camera-order cam_high,cam_left,cam_low,cam_right
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, cast

import cv2  # type: ignore
import h5py  # type: ignore
import numpy as np

try:
    from zarr.storage import LocalStore  # type: ignore[attr-defined]
except (ImportError, AttributeError):
    LocalStore = None  # type: ignore[misc, assignment]
try:
    from zarr.storage import DirectoryStore  # type: ignore[attr-defined]
except (ImportError, AttributeError):
    DirectoryStore = None  # type: ignore[misc, assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion_policy.common.replay_buffer import ReplayBuffer


PRIMARY_TIMESTAMP_CANDIDATES = (
    "timestamp",
    "observations/timestamps/reference_time",
    "observations/timestamp",
)

OPTIONAL_TIMING_DATASETS = {
    "timestamp_reference": "observations/timestamps/reference_time",
    "timestamp_callback": "observations/timestamps/callback_time",
    "sync_span_sec": "observations/sync_span_sec",
}

FIXED_OUTPUT_FREQUENCY_HZ = 10.0
FREQUENCY_MATCH_ATOL = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将 HDF5 轨迹集合转换为 Diffusion Policy 指定的数据目录结构。"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="包含 episode_*.hdf5 的目录。",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="输出目录，将创建 replay_buffer.zarr 与 videos 子目录。",
    )
    parser.add_argument(
        "--frequency",
        type=float,
        default=10.0,
        help="输出数据的目标控制频率 Hz。本脚本固定输出 10Hz 的统一时间轴。",
    )
    parser.add_argument(
        "--source-frequency",
        type=float,
        default=None,
        help="原始 HDF5 的采样频率 Hz。若与 --frequency 不同，会对低维和图像做同步降采样。",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=None,
        help="写入 MP4 视频的帧率。默认与 --frequency 保持一致；本脚本固定输出 10Hz 视频。",
    )
    parser.add_argument(
        "--camera-order",
        type=str,
        default=None,
        help="逗号分隔的相机名称顺序，用于映射到 0,1,2... 的视频文件名。例如：cam_high,cam_left。",
    )
    parser.add_argument(
        "--effort-key",
        type=str,
        default="observations/effort",
        help="力矩/力数据集路径；存在时将写入 robot_joint_effort。",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float64",
        help="低维数据写入 dtype（默认 float64，与官方数据一致）。",
    )
    parser.add_argument(
        "--stage-default",
        type=int,
        default=0,
        help="stage 字段默认值（例如 0 代表单阶段）。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若输出目录已存在则先删除。",
    )
    parser.add_argument(
        "--allow-fps-mismatch",
        action="store_true",
        help="允许 --video-fps 与 --frequency 不一致。仅当你确认原始数据确实存在不同采样率时使用。",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="只生成 replay_buffer.zarr，不写入视频文件（调试用）。",
    )
    parser.add_argument(
        "--column-selector",
        type=str,
        default="all",
        help=(
            "指定需要保留的动作/关节列。"
            " 可选值：all（默认，不裁剪）、left 或 right（分别取前/后 7 列），"
            " 也可以使用逗号分隔的索引列表，或使用 start:end 切片语法。"
        ),
    )
    parser.add_argument(
        "--angle-unit",
        choices=("degree", "radian"),
        default="degree",
        help="输入数据的角度单位。选择 degree 时会自动转换为弧度。",
    )
    parser.add_argument(
        "--binarize-gripper",
        action="store_true",
        default=False,
        help="将夹爪列（索引 6、13）二值化为 0/1。适用于刚性物体抓取；"
             "抓取柔性物体（如纸杯）时不要启用此选项，以保留连续开合度。",
    )
    return parser.parse_args()


def parse_camera_sequence(order_str: Optional[str], available: Sequence[str]) -> List[str]:
    if order_str is None:
        return sorted(available)
    result = [item.strip() for item in order_str.split(",") if item.strip()]
    missing = [name for name in result if name not in available]
    if missing:
        raise ValueError(f"camera-order 中包含未知名称: {missing}, 可用列表: {sorted(available)}")
    return result


def resolve_column_indices(selector: str, total: int) -> List[int]:
    spec = (selector or "all").strip().lower()
    if spec in ("all", "*"):
        return list(range(total))
    if spec in ("left", "left_arm"):
        if total < 7:
            raise ValueError("数据列数不足 7，无法选择 left。")
        return list(range(7))
    if spec in ("right", "right_arm"):
        if total < 7:
            raise ValueError("数据列数不足 7，无法选择 right。")
        return list(range(total - 7, total))

    indices: List[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            start_str, end_str = token.split(":", 1)
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else total
            if not (0 <= start < end <= total):
                raise ValueError(f"无效的切片范围：{token}，总列数为 {total}")
            indices.extend(range(start, end))
        else:
            idx = int(token)
            if idx < 0:
                idx += total
            if not (0 <= idx < total):
                raise ValueError(f"列索引 {idx} 超出范围 [0, {total})")
            indices.append(idx)

    if not indices:
        raise ValueError(f"列选择 {selector!r} 为空，请检查。")

    seen = set()
    unique = []
    for idx in indices:
        if idx not in seen:
            unique.append(idx)
            seen.add(idx)
    return unique


def select_columns(array: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    if array.ndim <= 1 or len(indices) == array.shape[1]:
        return array
    return array[:, indices]


def ensure_clean_output(path: Path, overwrite: bool) -> None:
    if path.exists():
        if overwrite:
            shutil.rmtree(path)
        else:
            raise FileExistsError(
                f"输出路径 {path} 已存在。如需覆盖请添加 --overwrite。"
            )
    path.mkdir(parents=True, exist_ok=False)


def read_dataset_safe(group: h5py.Group, key: str) -> Optional[np.ndarray]:
    obj = group.get(key, default=None)
    if isinstance(obj, h5py.Dataset):
        return np.asarray(obj[:])
    return None


def to_dtype(array: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if array.dtype != dtype:
        return array.astype(dtype)
    return array


def resolve_source_frequency(args: argparse.Namespace) -> float:
    if args.source_frequency is None:
        return float(args.frequency)
    if args.source_frequency <= 0:
        raise ValueError(f"--source-frequency 必须大于 0，当前为 {args.source_frequency}")
    return float(args.source_frequency)


def validate_fixed_output_frequency(args: argparse.Namespace) -> None:
    if not np.isclose(args.frequency, FIXED_OUTPUT_FREQUENCY_HZ, atol=FREQUENCY_MATCH_ATOL):
        raise ValueError(
            "该脚本固定输出 10Hz 数据，请将 --frequency 设为 10.0 "
            f"(当前为 {args.frequency})。"
        )
    if not np.isclose(args.video_fps, FIXED_OUTPUT_FREQUENCY_HZ, atol=FREQUENCY_MATCH_ATOL):
        raise ValueError(
            "该脚本固定输出 10Hz 视频，请将 --video-fps 设为 10.0 "
            f"(当前为 {args.video_fps})。"
        )


def validate_timestamp_array(
    array: Optional[np.ndarray], expected_len: int
) -> Optional[np.ndarray]:
    if array is None:
        return None
    arr = np.asarray(array, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    diffs = np.diff(arr)
    if diffs.size > 0 and np.any(diffs < -1e-9):
        return None
    return arr


def estimate_frequency_from_timestamps(timestamps: np.ndarray) -> Optional[float]:
    arr = np.asarray(timestamps, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < 2:
        return None
    diffs = np.diff(arr)
    valid_diffs = diffs[np.isfinite(diffs) & (diffs > 1e-9)]
    if valid_diffs.size == 0:
        return None
    return float(1.0 / np.mean(valid_diffs))


def read_primary_timestamp(
    h5_file: h5py.File, expected_len: int
) -> tuple[Optional[str], Optional[np.ndarray]]:
    for key in PRIMARY_TIMESTAMP_CANDIDATES:
        arr = validate_timestamp_array(read_dataset_safe(h5_file, key), expected_len=expected_len)
        if arr is not None:
            return key, arr
    return None, None


def read_optional_timing_arrays(
    h5_file: h5py.File, expected_len: int
) -> Dict[str, np.ndarray]:
    result: Dict[str, np.ndarray] = {}
    for out_key, h5_key in OPTIONAL_TIMING_DATASETS.items():
        arr = validate_timestamp_array(read_dataset_safe(h5_file, h5_key), expected_len=expected_len)
        if arr is not None:
            result[out_key] = arr

    sync_span = read_dataset_safe(h5_file, OPTIONAL_TIMING_DATASETS["sync_span_sec"])
    if sync_span is not None:
        sync_span_arr = np.asarray(sync_span, dtype=np.float64)
        if sync_span_arr.ndim == 1 and sync_span_arr.shape[0] == expected_len:
            result["sync_span_sec"] = sync_span_arr
    return result


def build_target_timestamps_from_frequency(
    n_steps: int, source_frequency: float, target_frequency: float
) -> np.ndarray:
    if n_steps <= 0:
        raise ValueError("时间重采样要求输入序列长度大于 0。")
    if source_frequency <= 0 or target_frequency <= 0:
        raise ValueError("source_frequency 和 target_frequency 必须都大于 0。")
    if source_frequency < target_frequency:
        raise ValueError(
            f"当前仅支持降采样：source_frequency={source_frequency} < target_frequency={target_frequency}"
        )
    if np.isclose(source_frequency, target_frequency, rtol=0.05, atol=1e-6):
        return np.arange(n_steps, dtype=np.float64) / target_frequency
    max_time = (n_steps - 1) / source_frequency
    return np.arange(
        0.0,
        max_time + 1e-9,
        1.0 / target_frequency,
        dtype=np.float64,
    )


def build_target_timestamps_from_source_timestamps(
    timestamps: np.ndarray, target_frequency: float
) -> np.ndarray:
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if timestamps.ndim != 1 or timestamps.shape[0] == 0:
        raise ValueError("基于时间戳重采样时，timestamps 必须是一维非空数组。")
    if target_frequency <= 0:
        raise ValueError(f"target_frequency 必须大于 0，当前为 {target_frequency}")

    estimated_frequency = estimate_frequency_from_timestamps(timestamps)
    if estimated_frequency is not None and estimated_frequency + 1e-6 < target_frequency * 0.95:
        raise ValueError(
            "基于时间戳检测到的有效频率低于目标 10Hz，无法稳定构造统一时间轴："
            f" estimated_frequency={estimated_frequency:.6g}Hz, "
            f"target_frequency={target_frequency:.6g}Hz"
        )
    if estimated_frequency is not None and np.isclose(
        estimated_frequency, target_frequency, rtol=0.05, atol=1e-6
    ):
        return np.arange(timestamps.shape[0], dtype=np.float64) / target_frequency

    relative_timestamps = timestamps - timestamps[0]
    return np.arange(
        0.0,
        relative_timestamps[-1] + 1e-9,
        1.0 / target_frequency,
        dtype=np.float64,
    )


def build_latest_before_or_at_indices_for_target_timestamps(
    source_timestamps: np.ndarray, target_timestamps: np.ndarray
) -> np.ndarray:
    source_timestamps = np.asarray(source_timestamps, dtype=np.float64)
    target_timestamps = np.asarray(target_timestamps, dtype=np.float64)
    if source_timestamps.ndim != 1 or source_timestamps.shape[0] == 0:
        raise ValueError("source_timestamps 必须是一维非空数组。")
    if target_timestamps.ndim != 1 or target_timestamps.shape[0] == 0:
        raise ValueError("target_timestamps 必须是一维非空数组。")

    relative_source = source_timestamps - source_timestamps[0]
    # 严格因果：只允许选择目标时刻及其之前的最新样本，不允许“看见未来”。
    insertion_indices = np.searchsorted(relative_source, target_timestamps, side="right")
    latest_indices = np.clip(insertion_indices - 1, 0, source_timestamps.shape[0] - 1)
    return latest_indices.astype(np.int64)


def temporal_subsample(array: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.asarray(array[indices])


def write_videos(
    images_group: h5py.Group,
    camera_names: Sequence[str],
    episode_idx: int,
    output_dir: Path,
    fps: float,
    frame_indices: Optional[np.ndarray] = None,
) -> None:
    episode_dir = output_dir / str(episode_idx)
    episode_dir.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]

    for cam_idx, cam_name in enumerate(camera_names):
        if cam_name not in images_group:
            raise KeyError(f"episode {episode_idx} 中缺少相机 {cam_name}")
        frames_ds = cast(h5py.Dataset, images_group[cam_name])
        if frames_ds.ndim != 4 or frames_ds.shape[-1] not in (1, 3):
            raise ValueError(f"{cam_name} 数据形状异常: {frames_ds.shape}")
        num_frames, height, width, channels = frames_ds.shape
        selected_indices = (
            np.arange(num_frames, dtype=np.int64)
            if frame_indices is None
            else np.asarray(frame_indices, dtype=np.int64)
        )
        if selected_indices.size == 0:
            raise ValueError(f"{cam_name} 没有可写入的视频帧。")
        if selected_indices[-1] >= num_frames:
            raise ValueError(
                f"{cam_name} 的采样索引超出范围：最大索引 {selected_indices[-1]} >= {num_frames}"
            )
        out_path = episode_dir / f"{cam_idx}.mp4"

        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))  # type: ignore[attr-defined]
        if not writer.isOpened():
            raise RuntimeError(f"无法打开视频写入器: {out_path}")

        try:
            for frame_idx in selected_indices:
                frame = np.asarray(frames_ds[int(frame_idx)])
                if frame.dtype != np.uint8:
                    if np.issubdtype(frame.dtype, np.floating):
                        max_val = float(frame.max()) if frame.size else 0.0
                        if max_val <= 1.0:
                            frame = np.clip(frame * 255.0, 0.0, 255.0)
                        frame = np.rint(frame).astype(np.uint8, copy=False)
                    else:
                        frame = np.clip(frame, 0, 255).astype(np.uint8, copy=False)
                if channels == 3:
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # type: ignore[attr-defined]
                else:
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)  # type: ignore[attr-defined]
                writer.write(frame_bgr)
        finally:
            writer.release()


def resolve_video_fps(args: argparse.Namespace) -> float:
    if args.frequency <= 0:
        raise ValueError(f"--frequency 必须大于 0，当前为 {args.frequency}")

    if args.video_fps is None:
        return float(args.frequency)

    if args.video_fps <= 0:
        raise ValueError(f"--video-fps 必须大于 0，当前为 {args.video_fps}")

    if (not np.isclose(args.video_fps, args.frequency)) and (not args.allow_fps_mismatch):
        raise ValueError(
            "--video-fps 与 --frequency 不一致，可能导致视频与低维状态时间轴错位。"
            "如你确认原始数据就是不同采样率，请显式添加 --allow-fps-mismatch。"
        )
    return float(args.video_fps)


def write_conversion_metadata(
    output_root: Path,
    input_dir: Path,
    h5_files: Sequence[Path],
    replay_buffer: ReplayBuffer,
    camera_names: Sequence[str],
    column_indices: Sequence[int],
    args: argparse.Namespace,
    conversion_state: Dict[str, object],
) -> None:
    episode_lengths = np.asarray(replay_buffer.episode_lengths, dtype=np.int64)
    replay_buffer_keys = sorted([str(key) for key, _ in replay_buffer.items()])
    timing_keys_written = conversion_state.get("timing_keys_written", set())
    if isinstance(timing_keys_written, set):
        timing_keys_written = sorted(str(x) for x in timing_keys_written)
    elif isinstance(timing_keys_written, (list, tuple)):
        timing_keys_written = [str(x) for x in timing_keys_written]
    else:
        timing_keys_written = []
    metadata = {
        "format_version": 1,
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_root.resolve()),
        "source_files": [path.name for path in h5_files],
        "n_source_files": len(h5_files),
        "n_episodes": int(replay_buffer.n_episodes),
        "n_steps": int(episode_lengths.sum()),
        "episode_lengths": [int(x) for x in episode_lengths.tolist()],
        "camera_order": list(camera_names),
        "column_selector": args.column_selector,
        "column_indices": [int(x) for x in column_indices],
        "input_angle_unit": args.angle_unit,
        "output_joint_unit": "radian" if args.angle_unit == "degree" else args.angle_unit,
        "gripper_value_range_note": "[0, 1] passthrough",
        "source_frequency_hz": float(args.source_frequency),
        "frequency_hz": float(args.frequency),
        "video_fps": float(args.video_fps),
        "fps_matches_frequency": bool(np.isclose(args.frequency, args.video_fps)),
        "temporally_resampled": bool(conversion_state.get("temporal_resample_performed", False)),
        "dtype": args.dtype,
        "stage_default": int(args.stage_default),
        "effort_key": args.effort_key,
        "skip_video": bool(args.skip_video),
        "replay_buffer_keys": replay_buffer_keys,
        "primary_timestamp_source_key": conversion_state.get("primary_timestamp_source_key"),
        "temporal_index_strategy": conversion_state.get(
            "temporal_index_strategy", "fixed_10hz_grid_latest_before_or_at"
        ),
        "action_alignment_strategy": conversion_state.get(
            "action_alignment_strategy", "latest_before_or_at_timestamp"
        ),
        "timing_keys_written": timing_keys_written,
        "timestamp_semantics": {
            "timestamp": "输出统一时间轴（相对秒），按 --frequency 生成，并与 zarr 行索引/视频帧索引一一对应。",
            "timestamp_source": "源 HDF5 主时间戳（相对 episode 起点的秒），用于保留真实采样时间。",
            "timestamp_source_abs": "源 HDF5 主时间戳的绝对秒数，固定使用 float64 保存。",
            "timestamp_alignment_error_sec": "timestamp_source - timestamp，表示真实采样时间相对输出统一时间轴的偏差。",
            "timestamp_reference": "HDF5 reference_time 的相对秒。",
            "timestamp_reference_abs": "HDF5 reference_time 的绝对秒数，固定使用 float64 保存。",
            "timestamp_callback": "HDF5 callback_time 的相对秒。",
            "timestamp_callback_abs": "HDF5 callback_time 的绝对秒数，固定使用 float64 保存。",
            "timestamp_callback_lag_sec": "callback_time - reference_time。",
            "sync_span_sec": "单步内各 topic 时间戳跨度（秒）。",
        },
    }
    metadata_path = output_root / "conversion_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def convert_episode(
    h5_path: Path,
    replay_buffer: ReplayBuffer,
    camera_names: Sequence[str],
    video_root: Path,
    args: argparse.Namespace,
    warn_state: Dict[str, object],
) -> None:
    with h5py.File(h5_path, "r") as hf:
        images_group: Optional[h5py.Group] = None
        action = np.asarray(cast(h5py.Dataset, hf["action"])[:])
        qpos = np.asarray(cast(h5py.Dataset, hf["observations/qpos"])[:])
        qvel = np.asarray(cast(h5py.Dataset, hf["observations/qvel"])[:])

        if action.ndim != 2:
            raise ValueError(f"{h5_path} 中 action 维度异常: {action.shape}")
        column_indices = resolve_column_indices(args.column_selector, action.shape[1])

        if action.shape[0] == 0:
            raise ValueError(f"{h5_path} action 序列为空。")

        if warn_state.get("column_selector") is None and column_indices != list(
            range(action.shape[1])
        ):
            print(f"  已选择列索引 {column_indices}")
            warn_state["column_selector"] = True

        raw_n_steps = action.shape[0]
        n_steps = raw_n_steps
        primary_timestamp_key, primary_timestamps = read_primary_timestamp(hf, expected_len=n_steps)
        optional_timing_arrays = read_optional_timing_arrays(hf, expected_len=n_steps)

        if (
            primary_timestamp_key is not None
            and primary_timestamps is not None
            and warn_state.get("primary_timestamp_source_key") is None
        ):
            estimated_frequency = estimate_frequency_from_timestamps(primary_timestamps)
            freq_msg = (
                f"，估计有效频率约 {estimated_frequency:.4f}Hz"
                if estimated_frequency is not None
                else ""
            )
            print(f"  使用 HDF5 时间戳 {primary_timestamp_key} 作为真实时间轴{freq_msg}")
            warn_state["primary_timestamp_source_key"] = primary_timestamp_key

        # 统一构造 10Hz 输出时间轴，然后让观测/状态/动作都投影到同一组目标时刻上。
        # 严格因果：每个目标时刻只取“该时刻及其之前”的最新样本，和在线推理保持一致。
        if primary_timestamps is not None:
            output_timestamps = build_target_timestamps_from_source_timestamps(
                timestamps=primary_timestamps,
                target_frequency=float(args.frequency),
            )
            temporal_indices = build_latest_before_or_at_indices_for_target_timestamps(
                source_timestamps=primary_timestamps,
                target_timestamps=output_timestamps,
            )
            temporal_index_strategy = "source_timestamps_to_fixed_10hz_latest_before_or_at"
        else:
            source_grid_timestamps = np.arange(n_steps, dtype=np.float64) / float(args.source_frequency)
            output_timestamps = build_target_timestamps_from_frequency(
                n_steps=n_steps,
                source_frequency=float(args.source_frequency),
                target_frequency=float(args.frequency),
            )
            temporal_indices = build_latest_before_or_at_indices_for_target_timestamps(
                source_timestamps=source_grid_timestamps,
                target_timestamps=output_timestamps,
            )
            temporal_index_strategy = "frequency_grid_to_fixed_10hz_latest_before_or_at"
            if warn_state.get("timestamp_fallback_warned") is None:
                print("  未检测到可用的显式时间戳，回退到基于频率假设的重采样。")
                warn_state["timestamp_fallback_warned"] = True

        warn_state["temporal_index_strategy"] = temporal_index_strategy
        warn_state["action_alignment_strategy"] = "latest_before_or_at_timestamp"
        if warn_state.get("temporal_resample") is None and len(output_timestamps) != n_steps:
            print(
                f"  已按统一 10Hz 时间轴重采样 ({temporal_index_strategy}): "
                f"{args.source_frequency:.6g}Hz -> {args.frequency:.6g}Hz, "
                f"步数 {n_steps} -> {len(output_timestamps)}"
            )
            warn_state["temporal_resample"] = True
        if len(output_timestamps) != n_steps:
            warn_state["temporal_resample_performed"] = True

        for name, arr in (("qpos", qpos), ("qvel", qvel)):
            if arr.shape[0] != n_steps:
                raise ValueError(
                    f"{h5_path} 中 {name} 长度 {arr.shape[0]} 与 action {n_steps} 不一致。"
                )
            if arr.ndim != 2:
                raise ValueError(f"{h5_path} 中 {name} 维度异常: {arr.shape}")
            if arr.shape[1] < max(column_indices) + 1:
                raise ValueError(
                    f"{h5_path} 中 {name} 的列数 {arr.shape[1]} 小于需要的索引 {column_indices}"
                )

        if not args.skip_video:
            images_group = cast(h5py.Group, hf["observations/images"])
            for cam_name in camera_names:
                if cam_name not in images_group:
                    raise KeyError(f"{h5_path} 中缺少相机 {cam_name}")
                frames_ds = cast(h5py.Dataset, images_group[cam_name])
                if frames_ds.shape[0] != n_steps:
                    raise ValueError(
                        f"{h5_path} 中相机 {cam_name} 帧数 {frames_ds.shape[0]} "
                        f"与 action 步数 {n_steps} 不一致。"
                    )

        action = temporal_subsample(action, temporal_indices)
        qpos = temporal_subsample(qpos, temporal_indices)
        qvel = temporal_subsample(qvel, temporal_indices)
        n_steps = action.shape[0]

        action = select_columns(action, column_indices)
        qpos = select_columns(qpos, column_indices)
        qvel = select_columns(qvel, column_indices)

        if args.angle_unit == "degree":
            angle_scale = np.pi / 180.0
            # 识别需要转换的列（排除夹爪）
            # 默认 RealMan 双臂结构：6 和 13 为夹爪，这些列不应进行角度转弧度
            gripper_indices = {6, 13}
            
            # 计算 mask: 哪些列是关节数据 (需要转换)
            # column_indices 包含当前保留的列对应的原始索引
            is_joint = np.array([idx not in gripper_indices for idx in column_indices], dtype=bool)

            # 只对关节数据进行缩放
            action[:, is_joint] *= angle_scale
            qpos[:, is_joint] *= angle_scale
            qvel[:, is_joint] *= angle_scale

            if warn_state.get("angle_unit") is None:
                print(f"  已将 action/qpos/qvel (排除夹爪列 {list(gripper_indices)}) 从角度转换为弧度。")
                warn_state["angle_unit"] = True

        action = np.nan_to_num(action, nan=0.0)
        qpos = np.nan_to_num(qpos, nan=0.0)
        qvel = np.nan_to_num(qvel, nan=0.0)

        if args.binarize_gripper:
            for gripper_col in (6, 13):
                if gripper_col < action.shape[1]:
                    action[:, gripper_col] = (action[:, gripper_col] > 0.5).astype(action.dtype)
                if gripper_col < qpos.shape[1]:
                    qpos[:, gripper_col] = (qpos[:, gripper_col] > 0.5).astype(qpos.dtype)

        dtype = np.dtype(args.dtype)
        data_dict: Dict[str, np.ndarray] = {
            "action": to_dtype(action, dtype),
            "robot_joint": to_dtype(qpos, dtype),
            "robot_joint_vel": to_dtype(qvel, dtype),
            "timestamp": to_dtype(output_timestamps, dtype),
            "stage": np.full((n_steps,), args.stage_default, dtype=np.int64),
        }

        timing_keys_written = warn_state.setdefault("timing_keys_written", set())
        if isinstance(timing_keys_written, set):
            timing_keys_written.update({"timestamp"})

        if primary_timestamps is not None:
            source_timestamps_abs = temporal_subsample(primary_timestamps, temporal_indices)
            source_timestamps_rel = source_timestamps_abs - primary_timestamps[0]
            data_dict["timestamp_source"] = to_dtype(source_timestamps_rel, dtype)
            data_dict["timestamp_source_abs"] = source_timestamps_abs.astype(np.float64, copy=False)
            data_dict["timestamp_alignment_error_sec"] = to_dtype(
                source_timestamps_rel - output_timestamps,
                dtype,
            )
            if isinstance(timing_keys_written, set):
                timing_keys_written.update(
                    {"timestamp_source", "timestamp_source_abs", "timestamp_alignment_error_sec"}
                )

        selected_optional_timing: Dict[str, np.ndarray] = {}
        for key, arr in optional_timing_arrays.items():
            selected_optional_timing[key] = temporal_subsample(arr, temporal_indices)

        if "timestamp_reference" in selected_optional_timing:
            reference_abs = selected_optional_timing["timestamp_reference"]
            if primary_timestamps is not None:
                data_dict["timestamp_reference"] = to_dtype(
                    reference_abs - primary_timestamps[0],
                    dtype,
                )
            data_dict["timestamp_reference_abs"] = reference_abs.astype(np.float64, copy=False)

        if "timestamp_callback" in selected_optional_timing:
            callback_abs = selected_optional_timing["timestamp_callback"]
            if primary_timestamps is not None:
                data_dict["timestamp_callback"] = to_dtype(
                    callback_abs - primary_timestamps[0],
                    dtype,
                )
            data_dict["timestamp_callback_abs"] = callback_abs.astype(np.float64, copy=False)

        if (
            "timestamp_reference" in selected_optional_timing
            and "timestamp_callback" in selected_optional_timing
        ):
            callback_lag = (
                selected_optional_timing["timestamp_callback"]
                - selected_optional_timing["timestamp_reference"]
            )
            data_dict["timestamp_callback_lag_sec"] = to_dtype(callback_lag, dtype)

        if "sync_span_sec" in selected_optional_timing:
            data_dict["sync_span_sec"] = to_dtype(selected_optional_timing["sync_span_sec"], dtype)

        if isinstance(timing_keys_written, set):
            timing_keys_written.update(
                key
                for key in (
                    "timestamp_reference",
                    "timestamp_reference_abs",
                    "timestamp_callback",
                    "timestamp_callback_abs",
                    "timestamp_callback_lag_sec",
                    "sync_span_sec",
                )
                if key in data_dict
            )

        # optional: effort
        effort = read_dataset_safe(hf, args.effort_key)
        if effort is not None:
            if effort.shape[0] != raw_n_steps:
                raise ValueError(
                    f"{h5_path} 中 effort 长度 {effort.shape[0]} 与原始 action {raw_n_steps} 不一致。"
                )
            effort = temporal_subsample(effort, temporal_indices)
            if effort.ndim == 2 and effort.shape[1] >= max(column_indices) + 1:
                effort = select_columns(effort, column_indices)
            effort = np.nan_to_num(effort, nan=0.0)
            data_dict["robot_joint_effort"] = to_dtype(effort, dtype)

        # 写入回放缓存
        replay_buffer.add_episode(data_dict, compressors="disk")

        # 写视频
        if not args.skip_video:
            assert images_group is not None
            write_videos(
                images_group=images_group,
                camera_names=camera_names,
                episode_idx=replay_buffer.n_episodes - 1,
                output_dir=video_root,
                fps=args.video_fps,
                frame_indices=temporal_indices,
            )


def main() -> None:
    args = parse_args()
    args.source_frequency = resolve_source_frequency(args)
    args.video_fps = resolve_video_fps(args)
    validate_fixed_output_frequency(args)

    input_dir = Path(args.input_dir).expanduser()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在：{input_dir}")

    h5_files = sorted(input_dir.glob("episode_*.hdf5"))
    if not h5_files:
        raise FileNotFoundError(f"{input_dir} 中未找到 episode_*.hdf5 文件。")

    # 确定相机顺序
    with h5py.File(h5_files[0], "r") as hf0:
        images_group = cast(h5py.Group, hf0["observations/images"])
        available_cameras = list(images_group.keys())
        action0 = np.asarray(cast(h5py.Dataset, hf0["action"])[:])
    camera_names = parse_camera_sequence(args.camera_order, available_cameras)
    column_indices = resolve_column_indices(args.column_selector, action0.shape[1])
    print(f"使用相机顺序: {camera_names}")
    print(f"原始频率: {args.source_frequency:.6g} Hz")
    print(f"控制频率: {args.frequency:.6g} Hz")
    print(f"视频帧率: {args.video_fps:.6g} fps")
    if not np.isclose(args.video_fps, args.frequency):
        print("[警告] 当前视频帧率与控制频率不一致，请确认原始数据确实存在不同采样率。")

    output_root = Path(args.output_dir).expanduser()
    ensure_clean_output(output_root, overwrite=args.overwrite)
    videos_root = output_root / "videos"
    videos_root.mkdir(parents=True, exist_ok=True)
    replay_buffer_path = output_root / "replay_buffer.zarr"

    # 初始化回放缓存（numpy backend，转换完成后再写入 zarr）
    replay_buffer = ReplayBuffer.create_empty_numpy()

    warn_state: Dict[str, object] = {}
    for idx, h5_path in enumerate(h5_files):
        print(f"[{idx+1}/{len(h5_files)}] 转换 {h5_path.name}")
        convert_episode(
            h5_path=h5_path,
            replay_buffer=replay_buffer,
            camera_names=camera_names,
            video_root=videos_root,
            args=args,
            warn_state=warn_state,
        )

    # 保存至 zarr 目录
    if LocalStore is not None:
        store = LocalStore(str(replay_buffer_path))  # type: ignore[call-arg]
    elif DirectoryStore is not None:
        store = DirectoryStore(str(replay_buffer_path))  # type: ignore[call-arg]
    else:
        raise ImportError("当前 zarr 版本既不提供 LocalStore，也不提供 DirectoryStore。")
    replay_buffer.save_to_store(store=store, if_exists="replace")
    write_conversion_metadata(
        output_root=output_root,
        input_dir=input_dir,
        h5_files=h5_files,
        replay_buffer=replay_buffer,
        camera_names=camera_names,
        column_indices=column_indices,
        args=args,
        conversion_state=warn_state,
    )

    print("转换完成：")
    print(f"  输出目录: {output_root}")
    print(f"  轨迹数: {replay_buffer.n_episodes}")
    print(f"  总步数: {replay_buffer.n_steps}")
    print(f"  元数据: {output_root / 'conversion_metadata.json'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        sys.exit(1)

