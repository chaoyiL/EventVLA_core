#!/usr/bin/env python3
"""Read-only inspector for an unknown LeRobot dataset.

Despite the historical filename, this program performs no conversion and never
modifies the inspected dataset.  It emits a compact JSON report containing the
facts needed to design a dataset-specific converter later.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


VIDEO_SUFFIXES = {".avi", ".mkv", ".mov", ".mp4", ".webm"}
METADATA_CANDIDATES = (
    "meta/info.json",
    "meta/modality.json",
    "meta/tasks.jsonl",
    "meta/tasks.parquet",
    "meta/episodes.jsonl",
    "meta/episodes",
    "meta/stats.json",
    "meta/stats_gr00t.json",
)


class InspectError(RuntimeError):
    """A user-actionable inspection error."""


def _load_pyarrow_parquet():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on the runtime
        raise InspectError(
            "pyarrow is required to inspect parquet files. Install the EventVLA requirements first."
        ) from exc
    return pq


def _load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise InspectError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise InspectError(f"Expected a JSON object in {path}")
    return value


def _summarize_jsonl(path: Path, sample_rows: int) -> dict[str, Any]:
    row_count = 0
    keys: set[str] = set()
    samples: list[Any] = []
    try:
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise InspectError(f"Expected an object at {path}:{line_number}")
                row_count += 1
                keys.update(str(key) for key in value)
                if len(samples) < sample_rows:
                    samples.append(_json_safe(value))
    except (OSError, json.JSONDecodeError) as exc:
        raise InspectError(f"Cannot read {path}: {exc}") from exc
    return {
        "format": "jsonl",
        "row_count": row_count,
        "keys": sorted(keys),
        "samples": samples,
    }


def _json_safe(value: Any, *, max_items: int = 16) -> Any:
    """Turn one representative cell into a compact JSON-safe value."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, str):
        return value if len(value) <= 200 else value[:197] + "..."
    if isinstance(value, (bool, int, float)):
        if isinstance(value, float) and not np.isfinite(value):
            return str(value)
        return value
    if isinstance(value, (list, tuple)):
        result = [_json_safe(item, max_items=max_items) for item in value[:max_items]]
        if len(value) > max_items:
            result.append(f"... ({len(value) - max_items} more)")
        return result
    if isinstance(value, dict):
        items = list(value.items())[:max_items]
        result = {str(key): _json_safe(item, max_items=max_items) for key, item in items}
        if len(value) > max_items:
            result["..."] = f"{len(value) - max_items} more keys"
        return result
    return str(value)


def _first_valid_value(values: list[Any]) -> Any:
    for value in values[:64]:
        if value is None:
            continue
        if isinstance(value, float) and np.isnan(value):
            continue
        return value
    return None


def _element_description(values: list[Any]) -> dict[str, Any]:
    value = _first_valid_value(values)
    if value is None:
        return {"all_first_64_values_null": True}
    array = np.asarray(value)
    description: dict[str, Any] = {
        "element_shape": list(array.shape),
        "element_dtype": str(array.dtype),
        "example": _json_safe(value),
    }

    observed_shapes: set[tuple[int, ...]] = set()
    for candidate in values[:64]:
        if candidate is None:
            continue
        try:
            observed_shapes.add(tuple(np.asarray(candidate).shape))
        except Exception:
            observed_shapes.add((999999,))
    description["observed_shapes_first_64"] = [list(shape) for shape in sorted(observed_shapes)]
    return description


def _describe_arrow_batch(batch: Any) -> dict[str, Any]:
    columns: dict[str, Any] = {}
    for field, column in zip(batch.schema, batch.columns):
        values = column.to_pylist()
        column_report = {
            "arrow_type": str(field.type),
            "null_count_in_sample": int(column.null_count),
        }
        column_report.update(_element_description(values))
        columns[str(field.name)] = column_report
    return {"row_count": int(batch.num_rows), "columns": columns}


def _read_parquet_description(path: Path) -> dict[str, Any]:
    pq = _load_pyarrow_parquet()
    try:
        parquet = pq.ParquetFile(path)
        batches = parquet.iter_batches(batch_size=64)
        first_batch = next(batches, None)
        if first_batch is None:
            return {"row_count": 0, "inspected_row_count": 0, "columns": {}}
    except InspectError:
        raise
    except Exception as exc:
        return {"read_error": f"{type(exc).__name__}: {exc}"}
    description = _describe_arrow_batch(first_batch)
    description["inspected_row_count"] = description.pop("row_count")
    description["row_count"] = int(parquet.metadata.num_rows)
    return description


def _metadata_table_report(dataset: Path, relative: str, sample_rows: int) -> dict[str, Any] | None:
    jsonl_path = dataset / f"meta/{relative}.jsonl"
    parquet_path = dataset / f"meta/{relative}.parquet"
    parquet_dir = dataset / f"meta/{relative}"
    try:
        if jsonl_path.exists():
            return {
                "path": str(jsonl_path.relative_to(dataset)),
                **_summarize_jsonl(jsonl_path, sample_rows),
            }
        if parquet_path.exists():
            paths = [parquet_path]
        elif parquet_dir.is_dir():
            paths = sorted(parquet_dir.glob("**/*.parquet"))
        else:
            return None
        if not paths:
            return {"format": "parquet", "files": [], "row_count": 0}
        pq = _load_pyarrow_parquet()

        row_count = 0
        schemas: dict[str, list[str]] = {}
        samples: list[Any] = []
        for path in paths:
            parquet = pq.ParquetFile(path)
            row_count += int(parquet.metadata.num_rows)
            schema_key = str(parquet.schema_arrow)
            schemas.setdefault(schema_key, []).append(str(path.relative_to(dataset)))
            if len(samples) < sample_rows:
                batch = next(parquet.iter_batches(batch_size=sample_rows - len(samples)), None)
                if batch is not None:
                    samples.extend(_json_safe(row) for row in batch.to_pylist())
        first_schema = pq.ParquetFile(paths[0]).schema_arrow
        return {
            "format": "parquet",
            "files": [str(path.relative_to(dataset)) for path in paths],
            "row_count": row_count,
            "columns": list(first_schema.names),
            "arrow_types": {field.name: str(field.type) for field in first_schema},
            "schema_variant_count": len(schemas),
            "samples": samples,
        }
    except InspectError:
        raise
    except Exception as exc:
        return {"read_error": f"{type(exc).__name__}: {exc}"}


def _detect_version(info: dict[str, Any], dataset: Path) -> dict[str, Any]:
    evidence: list[str] = []
    declared = info.get("codebase_version")
    if declared is not None:
        evidence.append(f"info.codebase_version={declared}")
    if (dataset / "meta/episodes.jsonl").exists():
        evidence.append("meta/episodes.jsonl exists (v2-style)")
    if (dataset / "meta/tasks.jsonl").exists():
        evidence.append("meta/tasks.jsonl exists (v2-style)")
    if (dataset / "meta/episodes").is_dir():
        evidence.append("meta/episodes/**/*.parquet exists (v3-style)")
    if (dataset / "meta/tasks.parquet").exists():
        evidence.append("meta/tasks.parquet exists (v3-style)")
    inferred = "unknown"
    if "v3" in str(declared).lower() or (dataset / "meta/tasks.parquet").exists():
        inferred = "v3"
    elif "v2" in str(declared).lower() or (dataset / "meta/tasks.jsonl").exists():
        inferred = "v2"
    return {"declared": declared, "inferred": inferred, "evidence": evidence}


def _find_data_parquets(dataset: Path) -> list[Path]:
    conventional = sorted((dataset / "data").glob("**/*.parquet"))
    if conventional:
        return conventional
    return sorted(path for path in dataset.glob("**/*.parquet") if "meta" not in path.parts)


def _video_report(dataset: Path, info: dict[str, Any], sample_paths: int) -> dict[str, Any]:
    video_paths = sorted(
        path
        for path in dataset.glob("**/*")
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    suffix_counts: dict[str, int] = {}
    for path in video_paths:
        suffix = path.suffix.lower()
        suffix_counts[suffix] = suffix_counts.get(suffix, 0) + 1
    features = info.get("features", {})
    declared_features = {
        str(key): _json_safe(value)
        for key, value in features.items()
        if isinstance(value, dict)
        and (value.get("dtype") == "video" or "video_info" in value or "video" in str(key))
    }
    return {
        "file_count": len(video_paths),
        "suffix_counts": suffix_counts,
        "sample_paths": [str(path.relative_to(dataset)) for path in video_paths[:sample_paths]],
        "declared_video_features": declared_features,
        "declared_video_path_template": info.get("video_path"),
    }


def inspect_dataset(
    dataset: Path,
    *,
    sample_parquets: int,
    sample_metadata_rows: int,
    sample_video_paths: int,
) -> dict[str, Any]:
    """Inspect a dataset without writing to it."""
    dataset = dataset.expanduser().resolve()
    if not dataset.is_dir():
        raise InspectError(f"Dataset directory does not exist: {dataset}")

    info_path = dataset / "meta/info.json"
    modality_path = dataset / "meta/modality.json"
    info = _load_json(info_path) if info_path.exists() else {}
    modality = _load_json(modality_path) if modality_path.exists() else None
    parquet_paths = _find_data_parquets(dataset)

    sampled_parquets: list[dict[str, Any]] = []
    for path in parquet_paths[:sample_parquets]:
        sampled_parquets.append(
            {
                "path": str(path.relative_to(dataset)),
                **_read_parquet_description(path),
            }
        )

    column_signatures: dict[str, int] = {}
    for sample in sampled_parquets:
        columns = sample.get("columns")
        if columns is None:
            continue
        signature = ", ".join(columns.keys())
        column_signatures[signature] = column_signatures.get(signature, 0) + 1

    return {
        "inspector": {
            "mode": "read_only",
            "dataset_was_modified": False,
            "sample_parquets_requested": sample_parquets,
        },
        "dataset_root": str(dataset),
        "version": _detect_version(info, dataset),
        "metadata_presence": {
            relative: (dataset / relative).exists() for relative in METADATA_CANDIDATES
        },
        "info_json": _json_safe(info, max_items=256),
        "modality_json": _json_safe(modality, max_items=256),
        "tasks_metadata": _metadata_table_report(dataset, "tasks", sample_metadata_rows),
        "episodes_metadata": _metadata_table_report(dataset, "episodes", sample_metadata_rows),
        "data": {
            "parquet_file_count": len(parquet_paths),
            "declared_data_path_template": info.get("data_path"),
            "sampled_files": sampled_parquets,
            "sampled_column_signatures": column_signatures,
        },
        "videos": _video_report(dataset, info, sample_video_paths),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="LeRobot dataset root to inspect")
    parser.add_argument(
        "--sample-parquets",
        type=int,
        default=3,
        help="Number of data parquet files to sample (default: 3)",
    )
    parser.add_argument(
        "--sample-metadata-rows",
        type=int,
        default=3,
        help="Number of task/episode metadata rows to include (default: 3)",
    )
    parser.add_argument(
        "--sample-video-paths",
        type=int,
        default=20,
        help="Number of video paths to include (default: 20)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional report path; without it the report is printed to stdout",
    )
    args = parser.parse_args(argv)
    for name in ("sample_parquets", "sample_metadata_rows", "sample_video_paths"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = inspect_dataset(
            args.dataset,
            sample_parquets=args.sample_parquets,
            sample_metadata_rows=args.sample_metadata_rows,
            sample_video_paths=args.sample_video_paths,
        )
        rendered = json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n"
        if args.output is None:
            sys.stdout.write(rendered)
        else:
            output = args.output.expanduser().resolve()
            dataset = args.dataset.expanduser().resolve()
            if output == dataset or dataset in output.parents:
                raise InspectError("--output must be outside the inspected dataset directory")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            print(f"Inspection report written to {output}", file=sys.stderr)
    except InspectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
