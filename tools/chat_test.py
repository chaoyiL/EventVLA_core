#!/usr/bin/env python3
"""Ask Qwen-VL what the robot is doing in the first frame of a LeRobot dataset."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

# Make both the repository root and the Python package root importable when this
# file is launched directly, without requiring an editable package install.
REPO_ROOT = Path(__file__).resolve().parents[1]
EVENTVLA_ROOT = REPO_ROOT / "EventVLA"
for import_root in (REPO_ROOT, EVENTVLA_ROOT):
    import_path = str(import_root)
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

import av
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf
from PIL import Image

from eventvla.model.modules.vlm import get_vlm_model


DEFAULT_QUESTION = "please describe what the robot is doing"
DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_DATASET = "~/.cache/huggingface/lerobot/chaoyi/green_clean_05_eventvla"


class ChatTestError(RuntimeError):
    """A user-actionable dataset or inference error."""


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ChatTestError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ChatTestError(f"expected a JSON object in {path}")
    return value


def first_episode_index(dataset: Path) -> int:
    episodes_path = dataset / "meta/episodes.jsonl"
    try:
        with episodes_path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    return int(json.loads(line)["episode_index"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ChatTestError(f"cannot determine first episode from {episodes_path}: {exc}") from exc
    raise ChatTestError(f"no episodes found in {episodes_path}")


def format_dataset_path(pattern: str, episode_index: int, chunk_size: int, **kwargs: Any) -> str:
    fields = {
        "episode_index": episode_index,
        "episode_chunk": episode_index // chunk_size,
        "chunk_index": episode_index // chunk_size,
        **kwargs,
    }
    try:
        return pattern.format(**fields)
    except (KeyError, ValueError) as exc:
        raise ChatTestError(f"unsupported dataset path pattern {pattern!r}: {exc}") from exc


def read_first_video_frame(video_path: Path) -> Image.Image:
    if not video_path.is_file():
        raise ChatTestError(f"video not found: {video_path}")
    try:
        with av.open(str(video_path)) as container:
            frame = next(container.decode(video=0), None)
            if frame is None:
                raise ChatTestError(f"video contains no frames: {video_path}")
            return frame.to_image().convert("RGB")
    except ChatTestError:
        raise
    except Exception as exc:
        raise ChatTestError(f"cannot decode {video_path}: {exc}") from exc


def read_embedded_image(value: Any, dataset: Path, parquet_path: Path) -> Image.Image:
    if isinstance(value, dict) and value.get("bytes"):
        try:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        except Exception as exc:
            raise ChatTestError(f"cannot decode embedded image in {parquet_path}: {exc}") from exc

    relative_path = value.get("path") if isinstance(value, dict) else None
    if relative_path:
        candidates = [dataset / relative_path, parquet_path.parent / relative_path]
        for candidate in candidates:
            if candidate.is_file():
                return Image.open(candidate).convert("RGB")
    raise ChatTestError(f"image cell in {parquet_path} has neither bytes nor a readable path")


def select_visual_keys(info: dict[str, Any], requested: list[str] | None) -> list[str]:
    features = info.get("features", {})
    available = [
        key
        for key, feature in features.items()
        if isinstance(feature, dict) and feature.get("dtype") in {"image", "video"}
    ]
    if requested:
        missing = sorted(set(requested) - set(available))
        if missing:
            raise ChatTestError(f"requested cameras not found: {missing}; available: {available}")
        return requested
    if not available:
        raise ChatTestError("dataset info.json declares no image/video features")
    return available


def load_first_observation(
    dataset_path: Path,
    requested_cameras: list[str] | None = None,
) -> tuple[int, list[str], list[Image.Image]]:
    dataset = dataset_path.expanduser().resolve()
    if not dataset.is_dir():
        raise ChatTestError(f"dataset directory does not exist: {dataset}")

    info = load_json(dataset / "meta/info.json")
    episode_index = first_episode_index(dataset)
    chunk_size = int(info.get("chunks_size", 1000))
    visual_keys = select_visual_keys(info, requested_cameras)
    features = info["features"]
    images: list[Image.Image] = []

    video_keys = [key for key in visual_keys if features[key].get("dtype") == "video"]
    image_keys = [key for key in visual_keys if features[key].get("dtype") == "image"]

    if video_keys:
        video_pattern = info.get("video_path")
        if not video_pattern:
            raise ChatTestError("video features exist but meta/info.json has no video_path")
        for video_key in video_keys:
            relative = format_dataset_path(
                video_pattern,
                episode_index,
                chunk_size,
                video_key=video_key,
            )
            images.append(read_first_video_frame(dataset / relative))

    if image_keys:
        data_pattern = info.get("data_path")
        if not data_pattern:
            raise ChatTestError("image features exist but meta/info.json has no data_path")
        relative = format_dataset_path(data_pattern, episode_index, chunk_size)
        parquet_path = dataset / relative
        if not parquet_path.is_file():
            raise ChatTestError(f"episode parquet not found: {parquet_path}")
        try:
            parquet = pq.ParquetFile(parquet_path)
            batch = next(parquet.iter_batches(batch_size=1, columns=image_keys), None)
        except Exception as exc:
            raise ChatTestError(f"cannot read {parquet_path}: {exc}") from exc
        if batch is None or batch.num_rows == 0:
            raise ChatTestError(f"episode parquet contains no rows: {parquet_path}")
        first_row = batch.to_pylist()[0]
        images.extend(read_embedded_image(first_row[key], dataset, parquet_path) for key in image_keys)

    # Preserve the exact order in which images were appended above.
    ordered_keys = video_keys + image_keys
    return episode_index, ordered_keys, images


def answer_question(
    images: list[Image.Image],
    question: str,
    model_id: str,
    device: str,
    max_new_tokens: int,
    attn_implementation: str,
) -> str:
    cfg = OmegaConf.create(
        {
            "framework": {
                "qwenvl": {
                    "base_vlm": model_id,
                    "attn_implementation": attn_implementation,
                }
            },
            "datasets": {"vla_data": {}},
        }
    )
    vlm = get_vlm_model(cfg)
    vlm.to(device)
    vlm.eval()

    inputs = vlm.build_qwenvl_inputs(
        images=[images],
        instructions=[question],
    )
    with torch.inference_mode():
        output_ids = vlm.generate(**inputs, max_new_tokens=max_new_tokens)

    answer_ids = [
        output[len(input_ids) :]
        for input_ids, output in zip(inputs.input_ids, output_ids, strict=False)
    ]
    answers = vlm.processor.batch_decode(
        answer_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return answers[0].strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local path")
    parser.add_argument(
        "--camera",
        action="append",
        help="Visual feature key to use; repeat for multiple cameras (default: all)",
    )
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--attn-implementation",
        choices=("sdpa", "eager", "flash_attention_2"),
        default="sdpa",
        help="Attention backend (default: sdpa, which does not require flash_attn)",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Only verify and report the selected first-frame images; do not load Qwen",
    )
    args = parser.parse_args(argv)
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available() and not args.inspect_only:
        parser.error("CUDA is unavailable; use --device cpu only if you accept very slow inference")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        episode_index, camera_keys, images = load_first_observation(args.dataset, args.camera)
        print(f"Dataset: {args.dataset.expanduser().resolve()}")
        print(f"Episode: {episode_index}")
        print(f"Frame:   0")
        print(f"Cameras: {', '.join(camera_keys)}")
        if args.inspect_only:
            print(f"Loaded {len(images)} image(s): {[image.size for image in images]}")
            return 0

        answer = answer_question(
            images=images,
            question=args.question,
            model_id=args.model,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            attn_implementation=args.attn_implementation,
        )
        print(f"Question: {args.question}")
        print(f"Answer:   {answer}")
    except ChatTestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
