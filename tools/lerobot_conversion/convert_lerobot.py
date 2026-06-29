#!/usr/bin/env python3
"""Convert compatible embedded-image LeRobot datasets for EventVLA.

Source assumptions are intentionally explicit:
- state/action use the documented 20-D bimanual Cartesian-delta layout;
- the two selected camera columns contain embedded JPEG wrist-camera frames;
- tactile image columns are not used;
- existing keyframe annotations are preserved; missing annotations become [].
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
DEFAULT_SOURCE_STATE_KEY = "observation.state"
DEFAULT_LEFT_CAMERA = "observation.images.camera0"
DEFAULT_RIGHT_CAMERA = "observation.images.camera1"
TARGET_STATE_KEY = "observation.state"
TARGET_ACTION_KEY = "action"
TARGET_CAMERAS = {
    "left": "observation.images.left_wrist",
    "right": "observation.images.right_wrist",
}
STANDARD_COLUMNS = (
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
)


class ConversionError(RuntimeError):
    """A user-actionable conversion error."""


def resolve_ffmpeg(requested: str | None) -> str:
    """Resolve ffmpeg from an explicit path, PATH, the active env, or Conda root."""
    candidates: list[Path | str] = []
    if requested:
        candidates.append(requested)
    else:
        candidates.extend(
            [
                "ffmpeg",
                Path(sys.executable).parent / "ffmpeg",
                Path(sys.executable).parents[3] / "bin/ffmpeg"
                if len(Path(sys.executable).parents) > 3
                else Path("/nonexistent/ffmpeg"),
            ]
        )
    for candidate in candidates:
        resolved = shutil.which(str(candidate))
        if resolved:
            return resolved
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise ConversionError(f"ffmpeg executable not found; searched: {searched}")


def _load_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - runtime dependent
        raise ConversionError("pyarrow is required; install the EventVLA requirements first") from exc
    return pa, pq


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConversionError(f"Expected a JSON object in {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ConversionError(f"Expected an object at {path}:{line_number}")
                rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"Cannot read {path}: {exc}") from exc
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def modality_metadata() -> dict[str, Any]:
    """Describe semantic slices without changing either 20-D vector."""
    return {
        "state": {
            "left_position_delta": {
                "start": 0, "end": 3, "absolute": False, "original_key": TARGET_STATE_KEY
            },
            "left_rotation_delta": {
                "start": 3,
                "end": 6,
                "absolute": False,
                "rotation_type": "axis_angle",
                "original_key": TARGET_STATE_KEY,
            },
            "left_gripper": {
                "start": 6, "end": 7, "absolute": True, "original_key": TARGET_STATE_KEY
            },
            "right_position_delta": {
                "start": 7, "end": 10, "absolute": False, "original_key": TARGET_STATE_KEY
            },
            "right_rotation_delta": {
                "start": 10,
                "end": 13,
                "absolute": False,
                "rotation_type": "axis_angle",
                "original_key": TARGET_STATE_KEY,
            },
            "right_gripper": {
                "start": 13, "end": 14, "absolute": True, "original_key": TARGET_STATE_KEY
            },
            "left_to_right_position_delta": {
                "start": 14, "end": 17, "absolute": False, "original_key": TARGET_STATE_KEY
            },
            "left_to_right_rotation_delta": {
                "start": 17,
                "end": 20,
                "absolute": False,
                "rotation_type": "axis_angle",
                "original_key": TARGET_STATE_KEY,
            },
        },
        "action": {
            "left_position_delta": {
                "start": 0, "end": 3, "absolute": False, "original_key": TARGET_ACTION_KEY
            },
            "left_rotation_delta": {
                "start": 3,
                "end": 9,
                "absolute": False,
                "rotation_type": "rotation_6d",
                "original_key": TARGET_ACTION_KEY,
            },
            "left_gripper": {
                "start": 9, "end": 10, "absolute": True, "original_key": TARGET_ACTION_KEY
            },
            "right_position_delta": {
                "start": 10, "end": 13, "absolute": False, "original_key": TARGET_ACTION_KEY
            },
            "right_rotation_delta": {
                "start": 13,
                "end": 19,
                "absolute": False,
                "rotation_type": "rotation_6d",
                "original_key": TARGET_ACTION_KEY,
            },
            "right_gripper": {
                "start": 19, "end": 20, "absolute": True, "original_key": TARGET_ACTION_KEY
            },
        },
        "video": {
            "left_wrist": {"original_key": TARGET_CAMERAS["left"]},
            "right_wrist": {"original_key": TARGET_CAMERAS["right"]},
        },
        "annotation": {
            "human.action.task_description": {"original_key": "task_index"},
        },
    }


def _feature_names(prefix: str, dimensions: list[int]) -> list[str]:
    names: list[str] = []
    for name, dimension in zip(
        (
            "left_position_delta",
            "left_rotation_delta",
            "left_gripper",
            "right_position_delta",
            "right_rotation_delta",
            "right_gripper",
            "left_to_right_position_delta",
            "left_to_right_rotation_delta",
        ) if prefix == "state" else (
            "left_position_delta",
            "left_rotation_delta",
            "left_gripper",
            "right_position_delta",
            "right_rotation_delta",
            "right_gripper",
        ),
        dimensions,
    ):
        names.extend(f"{name}_{index}" if dimension > 1 else name for index in range(dimension))
    return names


def info_metadata(
    *,
    source_info: dict[str, Any],
    source_cameras: dict[str, str],
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    fps: float,
    chunk_size: int,
    video_codec: str,
) -> dict[str, Any]:
    features: dict[str, Any] = {
        TARGET_STATE_KEY: {
            "dtype": "float32",
            "shape": [20],
            "names": _feature_names("state", [3, 3, 1, 3, 3, 1, 3, 3]),
        },
        TARGET_ACTION_KEY: {
            "dtype": "float32",
            "shape": [20],
            "names": _feature_names("action", [3, 6, 1, 3, 6, 1]),
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    source_features = source_info.get("features", {})
    for side, source_key in source_cameras.items():
        source_feature = source_features.get(source_key, {})
        shape = source_feature.get("shape")
        names = source_feature.get("names")
        if not isinstance(shape, list) or len(shape) != 3:
            raise ConversionError(f"Missing three-dimensional image shape for {source_key}")
        if not isinstance(names, list) or not {"height", "width"}.issubset(names):
            raise ConversionError(f"Missing height/width image names for {source_key}")
        channel_name = "channel" if "channel" in names else "channels" if "channels" in names else None
        if channel_name is None:
            raise ConversionError(f"Missing channel/channels image name for {source_key}")
        normalized_shape = [
            shape[names.index("height")],
            shape[names.index("width")],
            shape[names.index(channel_name)],
        ]
        features[TARGET_CAMERAS[side]] = {
            "dtype": "video",
            "shape": normalized_shape,
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": fps,
                "video.codec": "h264" if "264" in video_codec else video_codec,
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }
    return {
        "codebase_version": "v2.0",
        "robot_type": "bimanual_cartesian_delta_20d",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": total_tasks,
        "total_videos": total_episodes * len(source_cameras),
        "total_chunks": (total_episodes + chunk_size - 1) // chunk_size,
        "chunks_size": chunk_size,
        "fps": fps,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": features,
    }


def encode_jpegs_to_mp4(
    frames: list[dict[str, Any]], output: Path, *, fps: float, ffmpeg: str, codec: str
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        codec,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        output.as_posix(),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    assert process.stderr is not None
    try:
        for frame_index, frame in enumerate(frames):
            encoded = frame.get("bytes") if isinstance(frame, dict) else None
            if not encoded:
                raise ConversionError(f"Missing JPEG bytes at frame {frame_index} for {output.name}")
            process.stdin.write(encoded)
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace")
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise ConversionError(f"ffmpeg failed for {output}: {stderr.strip()}")


def _vector_array(column: Any, expected_dim: int, name: str) -> np.ndarray:
    values = np.asarray(column.to_pylist(), dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != expected_dim:
        raise ConversionError(f"{name} must have shape [T,{expected_dim}], got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ConversionError(f"{name} contains NaN or infinity")
    return values


def _statistics(values: np.ndarray) -> dict[str, list[float]]:
    return {
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
    }


def convert_dataset(
    source: Path,
    output: Path,
    *,
    max_episodes: int | None,
    overwrite: bool,
    ffmpeg: str | None,
    video_codec: str,
    source_state_key: str,
    source_action_key: str | None,
    left_camera: str,
    right_camera: str,
) -> None:
    pa, pq = _load_pyarrow()
    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if not source.is_dir():
        raise ConversionError(f"Source dataset does not exist: {source}")
    if source == output or source in output.parents or output in source.parents:
        raise ConversionError("Source and output must be separate, non-nested directories")
    ffmpeg = resolve_ffmpeg(ffmpeg)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise ConversionError(f"Output is not empty: {output}; pass --overwrite to replace it")

    source_info = load_json(source / "meta/info.json")
    fps = float(source_info.get("fps", 30))
    chunk_size = int(source_info.get("chunks_size", 1000))
    source_tasks = load_jsonl(source / "meta/tasks.jsonl")
    source_episodes = load_jsonl(source / "meta/episodes.jsonl")
    episodes_by_id = {int(row["episode_index"]): row for row in source_episodes}
    parquet_paths = sorted((source / "data").glob("**/*.parquet"))
    if max_episodes is not None:
        parquet_paths = parquet_paths[:max_episodes]
    if not parquet_paths:
        raise ConversionError("No source episode parquet files found")
    first_schema = set(pq.ParquetFile(parquet_paths[0]).schema_arrow.names)
    if source_action_key is None:
        source_action_key = next(
            (candidate for candidate in ("actions", "action") if candidate in first_schema),
            None,
        )
        if source_action_key is None:
            raise ConversionError("Cannot auto-detect action column; pass --action-key")
    source_cameras = {"left": left_camera, "right": right_camera}
    low_dim_columns = (source_state_key, source_action_key, *STANDARD_COLUMNS)

    temporary = output.parent / f".{output.name}.converting-{os.getpid()}"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    target_episodes: list[dict[str, Any]] = []
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    total_frames = 0

    try:
        for target_episode, parquet_path in enumerate(parquet_paths):
            table = pq.read_table(parquet_path)
            missing = (set(low_dim_columns) | set(source_cameras.values())) - set(table.column_names)
            if missing:
                raise ConversionError(f"{parquet_path} is missing columns: {sorted(missing)}")
            raw_episode_values = table["episode_index"].unique().to_pylist()
            if len(raw_episode_values) != 1:
                raise ConversionError(f"{parquet_path} contains multiple episodes: {raw_episode_values}")
            raw_episode = int(raw_episode_values[0])
            state = _vector_array(table[source_state_key], 20, source_state_key)
            action = _vector_array(table[source_action_key], 20, source_action_key)
            all_states.append(state)
            all_actions.append(action)

            for side, source_camera in source_cameras.items():
                target_camera = TARGET_CAMERAS[side]
                video_path = temporary / VIDEO_PATH.format(
                    episode_chunk=target_episode // chunk_size,
                    episode_index=target_episode,
                    video_key=target_camera,
                )
                encode_jpegs_to_mp4(
                    table[source_camera].to_pylist(),
                    video_path,
                    fps=fps,
                    ffmpeg=ffmpeg,
                    codec=video_codec,
                )

            arrays = []
            names = []
            for column_name in low_dim_columns:
                if column_name == source_action_key:
                    target_name = TARGET_ACTION_KEY
                elif column_name == source_state_key:
                    target_name = TARGET_STATE_KEY
                else:
                    target_name = column_name
                column = table[column_name]
                if target_name == "episode_index":
                    column = pa.chunked_array(
                        [pa.array(np.full(len(table), target_episode, dtype=np.int64))]
                    )
                elif target_name == "frame_index":
                    column = pa.chunked_array([pa.array(np.arange(len(table), dtype=np.int64))])
                elif target_name == "index":
                    column = pa.chunked_array(
                        [pa.array(np.arange(total_frames, total_frames + len(table), dtype=np.int64))]
                    )
                arrays.append(column)
                names.append(target_name)
            target_table = pa.Table.from_arrays(arrays, names=names)
            target_parquet = temporary / DATA_PATH.format(
                episode_chunk=target_episode // chunk_size,
                episode_index=target_episode,
            )
            target_parquet.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(target_table, target_parquet, compression="zstd")

            source_episode = episodes_by_id.get(raw_episode)
            if source_episode is None:
                raise ConversionError(f"Episode {raw_episode} is absent from meta/episodes.jsonl")
            keyframe_steps = source_episode.get(
                "keyframe_steps", source_episode.get("inspect_keyframe_steps", [])
            )
            if keyframe_steps is None:
                keyframe_steps = []
            keyframe_steps = [int(step) for step in keyframe_steps]
            if any(step < 0 or step >= len(table) for step in keyframe_steps):
                raise ConversionError(f"Episode {raw_episode} has out-of-range keyframe steps")
            target_episodes.append(
                {
                    "episode_index": target_episode,
                    "tasks": source_episode.get("tasks", []),
                    "length": len(table),
                    "dataset_from_index": total_frames,
                    "dataset_to_index": total_frames + len(table),
                    "keyframe_steps": keyframe_steps,
                }
            )
            total_frames += len(table)
            print(
                f"[{target_episode + 1}/{len(parquet_paths)}] episode {raw_episode} -> "
                f"{target_episode}: {len(table)} frames"
            )

        states = np.concatenate(all_states, axis=0)
        actions = np.concatenate(all_actions, axis=0)
        base_stats = {
            TARGET_STATE_KEY: _statistics(states),
            TARGET_ACTION_KEY: _statistics(actions),
        }
        # The stored action is already a hybrid delta-pose/absolute-gripper command.
        # Populate every loader cache slot to prevent a second, incorrect differencing pass.
        stats_by_mode = {mode: base_stats for mode in ("abs", "delta", "rel")}

        write_json(temporary / "meta/modality.json", modality_metadata())
        write_json(
            temporary / "meta/info.json",
            info_metadata(
                source_info=source_info,
                source_cameras=source_cameras,
                total_episodes=len(target_episodes),
                total_frames=total_frames,
                total_tasks=len(source_tasks),
                fps=fps,
                chunk_size=chunk_size,
                video_codec=video_codec,
            ),
        )
        write_json(temporary / "meta/stats_gr00t.json", stats_by_mode)
        write_jsonl(temporary / "meta/tasks.jsonl", source_tasks)
        write_jsonl(temporary / "meta/episodes.jsonl", target_episodes)

        if output.exists():
            shutil.rmtree(output)
        temporary.rename(output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(f"Converted {len(target_episodes)} episodes / {total_frames} frames into {output}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default="~/.cache/huggingface/lerobot/chaoyi/green_clean_05")
    parser.add_argument("--output", type=Path, default="~/.cache/huggingface/lerobot/chaoyi/green_clean_05_eventvla")
    parser.add_argument("--max-episodes", type=int, help="Convert only the first N episodes for testing")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--ffmpeg", help="ffmpeg path; omitted means auto-detect")
    parser.add_argument("--video-codec", default="libopenh264")
    parser.add_argument("--state-key", default=DEFAULT_SOURCE_STATE_KEY)
    parser.add_argument(
        "--action-key",
        help="Source action column; omitted means auto-detect actions/action",
    )
    parser.add_argument("--left-camera", default=DEFAULT_LEFT_CAMERA)
    parser.add_argument("--right-camera", default=DEFAULT_RIGHT_CAMERA)
    args = parser.parse_args(argv)
    if args.max_episodes is not None and args.max_episodes <= 0:
        parser.error("--max-episodes must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        convert_dataset(
            args.source,
            args.output,
            max_episodes=args.max_episodes,
            overwrite=args.overwrite,
            ffmpeg=args.ffmpeg,
            video_codec=args.video_codec,
            source_state_key=args.state_key,
            source_action_key=args.action_key,
            left_camera=args.left_camera,
            right_camera=args.right_camera,
        )
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
