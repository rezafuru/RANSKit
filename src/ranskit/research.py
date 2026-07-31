from __future__ import annotations

import hashlib
import math
import os
import platform
import re
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeAlias, cast

import numpy as np
import numpy.typing as npt

from .trace import Sample, Stream, Trace, iter_streams


class VerificationError(RuntimeError):
    pass


_SHA256_PATTERN = re.compile(r"sha256:[0-9a-f]{64}\Z")
_MAX_INT64 = (1 << 63) - 1
Int32Array: TypeAlias = npt.NDArray[np.int32]
Int64Array: TypeAlias = npt.NDArray[np.int64]
_THREAD_ENV_KEYS = {
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
}


def _attribute(value: Any, name: str, context: str) -> Any:
    try:
        return getattr(value, name)
    except (AttributeError, OSError) as error:
        raise VerificationError(f"{context} has no usable {name}") from error


def _method(value: Any, name: str, context: str) -> Any:
    method = _attribute(value, name, context)
    if not callable(method):
        raise VerificationError(f"{context} {name} is not callable")
    return method


def _runs(indexes: Int32Array) -> Int64Array:
    if indexes.size == 0:
        return np.empty(0, dtype=np.int64)
    changes = np.flatnonzero(indexes[1:] != indexes[:-1]) + 1
    bounds = np.concatenate(([0], changes, [indexes.size]))
    return np.diff(bounds)


def inspect_trace(trace: Trace) -> dict[str, Any]:
    role_totals: dict[str, dict[str, int]] = {}
    table_usage: dict[str, dict[str, Any]] = {
        table_id: {
            "streams": 0,
            "symbols": 0,
            "used_rows": set(),
            "same_index_runs": 0,
            "same_index_run_total": 0,
            "same_index_run_max": 0,
            "escape_symbols": 0,
        }
        for table_id in trace.tables
    }
    stream_count = 0
    symbol_count = 0
    reference_bytes = 0
    for _, stream in iter_streams(trace):
        stream_count += 1
        symbols = int(stream.symbols.size)
        refs = len(stream.reference or b"")
        symbol_count += symbols
        reference_bytes += refs
        role = stream.role or "unlabeled"
        role_data = role_totals.setdefault(
            role, {"streams": 0, "symbols": 0, "reference_bytes": 0}
        )
        role_data["streams"] += 1
        role_data["symbols"] += symbols
        role_data["reference_bytes"] += refs
        usage = table_usage[stream.table_id]
        usage["streams"] += 1
        usage["symbols"] += symbols
        usage["used_rows"].update(int(value) for value in np.unique(stream.indexes))
        run_lengths = _runs(stream.indexes)
        usage["same_index_runs"] += int(run_lengths.size)
        usage["same_index_run_total"] += int(run_lengths.sum())
        if run_lengths.size:
            usage["same_index_run_max"] = max(
                usage["same_index_run_max"], int(run_lengths.max())
            )
        table = trace.tables[stream.table_id]
        if table.contract == "indexed-cdf-offset-sentinel-v1" and stream.indexes.size:
            row_offsets = table.offsets[stream.indexes].astype(np.int64)
            max_values = table.lengths[stream.indexes] - 2
            local = stream.symbols.astype(np.int64) - row_offsets
            usage["escape_symbols"] += int(
                np.count_nonzero((local < 0) | (local >= max_values))
            )
    tables: dict[str, Any] = {}
    for table_id, table in trace.tables.items():
        usage = table_usage[table_id]
        run_count = usage.pop("same_index_runs")
        run_total = usage.pop("same_index_run_total")
        used_rows = usage.pop("used_rows")
        tables[table_id] = {
            "label": table.label,
            "rows": table.rows,
            "precision_bits": table.precision_bits,
            "cdf_entries": int(table.lengths.sum(dtype=np.int64)),
            "used_rows": len(used_rows),
            "mean_same_index_run": run_total / run_count if run_count else 0.0,
            **usage,
        }
    return {
        "schema": "eec.inspect",
        "version": 1,
        "trace": {
            "name": trace.path.name,
            "content_sha256": trace.content_sha256,
            "manifest_sha256": trace.manifest_sha256,
        },
        "totals": {
            "samples": len(trace.samples),
            "streams": stream_count,
            "tables": len(trace.tables),
            "symbols": symbol_count,
            "reference_bytes": reference_bytes,
        },
        "roles": role_totals,
        "tables": tables,
        "provenance": dict(trace.provenance),
    }


def _backend_info(alias: str, backend: Any) -> dict[str, Any]:
    if not isinstance(alias, str) or not alias:
        raise VerificationError("backend aliases must be nonempty strings")
    info = _attribute(backend, "info", f"backend {alias}")
    if not isinstance(info, Mapping):
        raise VerificationError(f"backend {alias} info is not a mapping")
    required = ("name", "version", "revision", "bitstream_format", "config")
    if set(info) != set(required):
        raise VerificationError(
            f"backend {alias} info must contain exactly {', '.join(required)}"
        )
    if any(not isinstance(info[key], str) or not info[key] for key in required[:-1]):
        raise VerificationError(f"backend {alias} info has invalid strings")
    if not isinstance(info["config"], Mapping):
        raise VerificationError(f"backend {alias} config is not a mapping")
    try:
        _finite_json(info["config"], f"backend {alias} config")
    except ValueError as error:
        raise VerificationError(f"backend {alias} config is invalid") from error
    return dict(info)


def _prepare(trace: Trace, backends: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    prepared: dict[str, dict[str, Any]] = {}
    for alias, backend in backends.items():
        _backend_info(alias, backend)
        prepare = _method(backend, "prepare", f"backend {alias}")
        prepared_tables: dict[str, Any] = {}
        for table_id, table in trace.tables.items():
            codec = prepare(table)
            _method(codec, "encode", f"backend {alias} prepared table {table_id}")
            _method(codec, "decode", f"backend {alias} prepared table {table_id}")
            prepared_tables[table_id] = codec
        prepared[alias] = prepared_tables
    return prepared


def _encoded(
    prepared: Mapping[str, Mapping[str, Any]],
    stream: Stream,
) -> dict[str, bytes]:
    output: dict[str, bytes] = {}
    for alias, tables in prepared.items():
        codec = tables[stream.table_id]
        payload = _method(codec, "encode", f"backend {alias} codec")(
            stream.symbols, stream.indexes
        )
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise VerificationError(f"backend {alias} encode did not return bytes")
        output[alias] = bytes(payload)
    return output


def _assert_symbols(
    alias: str,
    sample: Sample,
    stream: Stream,
    decoded: Any,
    reason: str,
) -> None:
    try:
        result = np.asarray(decoded)
    except (TypeError, ValueError, OverflowError) as error:
        raise VerificationError(f"{alias} {reason} returned invalid symbols") from error
    if result.ndim != 1 or result.dtype.kind not in "iu":
        raise VerificationError(
            f"{alias} {reason} must return a one-dimensional integer array"
        )
    if result.size and (
        int(result.min()) < np.iinfo(np.int32).min
        or int(result.max()) > np.iinfo(np.int32).max
    ):
        raise VerificationError(f"{alias} {reason} returned symbols outside int32")
    result = result.astype(np.int32, copy=False)
    if result.shape != stream.symbols.shape:
        raise VerificationError(
            f"{alias} {reason} size mismatch at {sample.id}/{stream.ordinal}"
        )
    mismatch = np.flatnonzero(result != stream.symbols)
    if mismatch.size:
        index = int(mismatch[0])
        raise VerificationError(
            f"{alias} {reason} mismatch at {sample.id}/{stream.ordinal} symbol {index}"
        )


def verify_trace(trace: Trace, backends: Mapping[str, Any]) -> dict[str, Any]:
    if not backends:
        raise VerificationError("at least one backend is required")
    if not trace.tables or not trace.samples:
        raise VerificationError("trace must contain tables and samples")
    if any(
        not sample.streams or any(stream.symbols.size == 0 for stream in sample.streams)
        for sample in trace.samples
    ):
        raise VerificationError("trace samples and streams must be nonempty")
    prepared = _prepare(trace, backends)
    infos = {
        alias: _backend_info(alias, backend) for alias, backend in backends.items()
    }
    backend_results = {
        alias: {
            "streams": 0,
            "symbols": 0,
            "bytes": 0,
            "reference_matches": 0,
            "reference_decodes": 0,
        }
        for alias in backends
    }
    pair_results: dict[tuple[str, str], dict[str, Any]] = {}
    aliases = list(backends)
    for left_index, left in enumerate(aliases):
        for right in aliases[left_index + 1 :]:
            pair_results[(left, right)] = {
                "left": left,
                "right": right,
                "same_format": infos[left]["bitstream_format"]
                == infos[right]["bitstream_format"],
                "byte_matches": 0,
                "cross_decodes": 0,
            }
    for sample, stream in iter_streams(trace):
        payloads = _encoded(prepared, stream)
        for alias, payload in payloads.items():
            codec = prepared[alias][stream.table_id]
            _assert_symbols(
                alias,
                sample,
                stream,
                _method(codec, "decode", f"backend {alias} codec")(
                    payload, stream.indexes
                ),
                "roundtrip",
            )
            result = backend_results[alias]
            result["streams"] += 1
            result["symbols"] += int(stream.symbols.size)
            result["bytes"] += len(payload)
            if (
                stream.reference is not None
                and stream.bitstream_format == infos[alias]["bitstream_format"]
            ):
                if payload != stream.reference:
                    limit = min(len(payload), len(stream.reference))
                    offset = next(
                        (
                            index
                            for index in range(limit)
                            if payload[index] != stream.reference[index]
                        ),
                        limit,
                    )
                    raise VerificationError(
                        f"{alias} reference byte mismatch at "
                        f"{sample.id}/{stream.ordinal} byte {offset}"
                    )
                result["reference_matches"] += 1
                _assert_symbols(
                    alias,
                    sample,
                    stream,
                    _method(codec, "decode", f"backend {alias} codec")(
                        stream.reference, stream.indexes
                    ),
                    "reference decode",
                )
                result["reference_decodes"] += 1
        for (left, right), pair in pair_results.items():
            if not pair["same_format"]:
                continue
            if payloads[left] != payloads[right]:
                raise VerificationError(
                    f"{left}/{right} differential byte mismatch at "
                    f"{sample.id}/{stream.ordinal}"
                )
            pair["byte_matches"] += 1
            _assert_symbols(
                left,
                sample,
                stream,
                _method(
                    prepared[left][stream.table_id],
                    "decode",
                    f"backend {left} codec",
                )(payloads[right], stream.indexes),
                f"cross-decode from {right}",
            )
            _assert_symbols(
                right,
                sample,
                stream,
                _method(
                    prepared[right][stream.table_id],
                    "decode",
                    f"backend {right} codec",
                )(payloads[left], stream.indexes),
                f"cross-decode from {left}",
            )
            pair["cross_decodes"] += 2
    return {
        "schema": "eec.verify",
        "version": 1,
        "passed": True,
        "trace": {"content_sha256": trace.content_sha256},
        "backend_info": infos,
        "backends": backend_results,
        "pairwise": list(pair_results.values()),
    }


def _sync(backend: Any) -> None:
    try:
        synchronize = backend.synchronize
    except AttributeError:
        return
    except OSError as error:
        raise VerificationError("backend synchronize is unavailable") from error
    if not callable(synchronize):
        raise VerificationError("backend synchronize is not callable")
    synchronize()


def _run_sample(
    operation: str,
    sample: Sample,
    codecs: Mapping[str, Any],
    payloads: Sequence[bytes] | None,
) -> tuple[int, int]:
    symbols = 0
    byte_count = 0
    if operation == "encode":
        for stream in sample.streams:
            payload = bytes(
                _method(codecs[stream.table_id], "encode", "prepared codec")(
                    stream.symbols, stream.indexes
                )
            )
            symbols += int(stream.symbols.size)
            byte_count += len(payload)
        return symbols, byte_count
    if payloads is None:
        raise ValueError("decode payloads are missing")
    for stream, payload in zip(sample.streams, payloads):
        _method(codecs[stream.table_id], "decode", "prepared codec")(
            payload, stream.indexes
        )
        symbols += int(stream.symbols.size)
        byte_count += len(payload)
    return symbols, byte_count


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("benchmark summary requires raw rows")
    elapsed = [int(row["elapsed_ns"]) for row in rows]
    symbols = sum(int(row["symbols"]) for row in rows)
    byte_count = sum(int(row["bytes"]) for row in rows)
    if any(value <= 0 for value in elapsed):
        raise ValueError("benchmark elapsed times must be positive")
    if symbols <= 0:
        raise ValueError("benchmark rows must contain symbols")
    mean = statistics.fmean(elapsed)
    stdev = statistics.pstdev(elapsed)
    median = statistics.median(elapsed)
    total_ns = sum(elapsed)
    sample_cov: dict[str, float] = {}
    for sample_id in sorted({str(row["sample_id"]) for row in rows}):
        sample_elapsed = [
            int(row["elapsed_ns"]) for row in rows if row["sample_id"] == sample_id
        ]
        sample_mean = statistics.fmean(sample_elapsed)
        sample_cov[sample_id] = statistics.pstdev(sample_elapsed) / sample_mean
    return {
        "n": len(rows),
        "median_ns": median,
        "p90_ns": float(np.percentile(elapsed, 90)),
        "p99_ns": float(np.percentile(elapsed, 99)),
        "mean_ns": mean,
        "stdev_ns": stdev,
        "cov": max(sample_cov.values()),
        "sample_cov": sample_cov,
        "symbols": symbols,
        "bytes": byte_count,
        "ns_per_symbol": total_ns / symbols,
        "msym_s": symbols * 1000.0 / total_ns,
    }


def _file_sha(path: str | None) -> str | None:
    if not path:
        return None
    try:
        candidate = Path(path)
        if not candidate.is_file():
            return None
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    except OSError:
        return None
    return f"sha256:{digest.hexdigest()}"


def _environment() -> dict[str, Any]:
    affinity: list[int] | str
    affinity_function = cast(
        "Callable[[int], Iterable[int]] | None",
        os.__dict__.get("sched_getaffinity"),
    )
    try:
        affinity = (
            sorted(affinity_function(0)) if callable(affinity_function) else "unknown"
        )
    except OSError:
        affinity = "unknown"
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "cpu": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count(),
        "affinity": affinity,
        "python": platform.python_version(),
        "threads": {
            key: os.environ[key]
            for key in sorted(_THREAD_ENV_KEYS)
            if key in os.environ
        },
    }


def benchmark_trace(
    trace: Trace,
    backends: Mapping[str, Any],
    *,
    operations: Sequence[str] = ("encode", "decode"),
    warmup: int = 20,
    samples: int = 200,
    schedule: str = "alternating",
    command: Sequence[str] | None = None,
    require_cov: float | None = None,
) -> dict[str, Any]:
    if not trace.samples:
        raise ValueError("benchmark trace has no samples")
    if any(
        not sample.streams or any(stream.symbols.size == 0 for stream in sample.streams)
        for sample in trace.samples
    ):
        raise ValueError("benchmark samples and streams must contain symbols")
    if (
        not isinstance(warmup, int)
        or isinstance(warmup, bool)
        or not isinstance(samples, int)
        or isinstance(samples, bool)
        or warmup < 0
        or samples <= 0
    ):
        raise ValueError("warmup must be nonnegative and samples must be positive")
    if require_cov is not None and (
        isinstance(require_cov, bool)
        or not isinstance(require_cov, (int, float))
        or not math.isfinite(require_cov)
        or require_cov < 0
    ):
        raise ValueError("require_cov must be a finite nonnegative number")
    if require_cov is not None and samples < 2:
        raise ValueError("a CoV noise gate requires at least two repetitions")
    if schedule != "alternating":
        raise ValueError("only the alternating schedule is supported")
    operations = tuple(operations)
    if (
        not operations
        or len(set(operations)) != len(operations)
        or any(op not in {"encode", "decode"} for op in operations)
    ):
        raise ValueError("operations must contain unique encode and/or decode values")
    verification = verify_trace(trace, backends)
    prepared = _prepare(trace, backends)
    infos = {
        alias: _backend_info(alias, backend) for alias, backend in backends.items()
    }
    aliases = list(backends)
    decode_payloads: dict[str, list[list[bytes]]] = {}
    if "decode" in operations:
        for alias in aliases:
            decode_payloads[alias] = []
            for sample in trace.samples:
                decode_payloads[alias].append(
                    [
                        bytes(
                            _method(
                                prepared[alias][stream.table_id],
                                "encode",
                                f"backend {alias} codec",
                            )(stream.symbols, stream.indexes)
                        )
                        for stream in sample.streams
                    ]
                )
    raw: list[dict[str, Any]] = []
    for operation in operations:
        for repetition in range(warmup):
            for sample_index, sample in enumerate(trace.samples):
                cycle = repetition * len(trace.samples) + sample_index
                for offset in range(len(aliases)):
                    alias = aliases[(cycle + offset) % len(aliases)]
                    _sync(backends[alias])
                    _run_sample(
                        operation,
                        sample,
                        prepared[alias],
                        (
                            decode_payloads[alias][sample_index]
                            if operation == "decode"
                            else None
                        ),
                    )
                    _sync(backends[alias])
        for repetition in range(samples):
            for sample_index, sample in enumerate(trace.samples):
                cycle = repetition * len(trace.samples) + sample_index
                for offset in range(len(aliases)):
                    alias = aliases[(cycle + offset) % len(aliases)]
                    payloads = (
                        decode_payloads[alias][sample_index]
                        if operation == "decode"
                        else None
                    )
                    _sync(backends[alias])
                    start = time.perf_counter_ns()
                    symbol_count, byte_count = _run_sample(
                        operation, sample, prepared[alias], payloads
                    )
                    _sync(backends[alias])
                    elapsed = max(1, time.perf_counter_ns() - start)
                    raw.append(
                        {
                            "backend": alias,
                            "operation": operation,
                            "iteration": repetition,
                            "sample_id": sample.id,
                            "elapsed_ns": elapsed,
                            "symbols": symbol_count,
                            "bytes": byte_count,
                        }
                    )
    summaries: dict[str, dict[str, Any]] = {}
    for alias in aliases:
        summaries[alias] = {}
        for operation in operations:
            rows = [
                row
                for row in raw
                if row["backend"] == alias and row["operation"] == operation
            ]
            summaries[alias][operation] = _summary(rows)
    failures = [
        {
            "backend": alias,
            "operation": operation,
            "cov": values["cov"],
        }
        for alias, operation_summaries in summaries.items()
        for operation, values in operation_summaries.items()
        if require_cov is not None and values["cov"] > require_cov
    ]
    artifacts: dict[str, str | None] = {}
    for alias in aliases:
        try:
            artifact_path = getattr(backends[alias], "artifact_path", None)
        except OSError:
            artifact_path = None
        artifacts[alias] = _file_sha(artifact_path)
    return {
        "schema": "eec.benchmark",
        "version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "trace": {
            "content_sha256": trace.content_sha256,
            "manifest_sha256": trace.manifest_sha256,
            "samples": len(trace.samples),
            "symbols": sum(
                int(stream.symbols.size) for _, stream in iter_streams(trace)
            ),
        },
        "backend_info": infos,
        "backend_artifacts": artifacts,
        "protocol": {
            "operations": list(operations),
            "timed_unit": "sample",
            "stream_order": "recorded",
            "clock": "perf_counter_ns",
            "warmup": warmup,
            "repetitions_per_sample": samples,
            "samples_per_backend_operation": samples * len(trace.samples),
            "schedule": schedule,
            "table_preparation": "outside timing",
            "decode_payload_preparation": "outside timing",
            "synchronization": "backend hook around timed span",
        },
        "command": list(command or sys.argv),
        "environment": _environment(),
        "verification": verification,
        "raw": raw,
        "summaries": summaries,
        "noise_gate": {
            "metric": "max-within-sample-cov",
            "threshold": require_cov,
            "passed": not failures,
            "failures": failures,
        },
    }


def _result_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _result_keys(value: Mapping[str, Any], name: str, expected: set[str]) -> None:
    keys = set(value)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        detail = missing[0] if missing else extra[0]
        raise ValueError(f"{name} has invalid field {detail}")


def _result_int(
    value: Any,
    name: str,
    minimum: int = 0,
    maximum: int = _MAX_INT64,
) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < minimum
        or value > maximum
    ):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _result_number(value: Any, name: str, minimum: float = 0.0) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be finite and >= {minimum}")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite and >= {minimum}") from error
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return result


def _result_hash(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be a SHA-256 identifier")
    return value


def _finite_json(value: Any, name: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} contains a non-finite number")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{name} has a non-string key")
            _finite_json(item, f"{name}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _finite_json(item, f"{name}[{index}]")
        return
    raise ValueError(f"{name} is not JSON-compatible")


def _validate_environment(value: Any) -> dict[str, Any]:
    environment = _result_mapping(value, "environment")
    _result_keys(
        environment,
        "environment",
        {
            "affinity",
            "architecture",
            "cpu",
            "logical_cpus",
            "os",
            "os_release",
            "python",
            "threads",
        },
    )
    for key in ("architecture", "cpu", "os", "os_release", "python"):
        if not isinstance(environment[key], str) or not environment[key]:
            raise ValueError(f"environment.{key} must be a nonempty string")
    logical_cpus = environment["logical_cpus"]
    if logical_cpus is not None:
        _result_int(logical_cpus, "environment.logical_cpus", 1)
    affinity = environment["affinity"]
    if affinity != "unknown" and (
        not isinstance(affinity, list)
        or not affinity
        or any(
            not isinstance(cpu, int) or isinstance(cpu, bool) or cpu < 0
            for cpu in affinity
        )
        or affinity != sorted(set(affinity))
    ):
        raise ValueError("environment.affinity is invalid")
    threads = _result_mapping(environment["threads"], "environment.threads")
    if not set(threads) <= _THREAD_ENV_KEYS or any(
        not isinstance(key, str) or not isinstance(item, str)
        for key, item in threads.items()
    ):
        raise ValueError("environment.threads must map strings to strings")
    return dict(environment)


def _validate_backend_info(value: Any, aliases: set[str]) -> dict[str, Any]:
    records = _result_mapping(value, "backend_info")
    if set(records) != aliases:
        raise ValueError("backend_info aliases do not match summaries")
    result: dict[str, Any] = {}
    for alias in aliases:
        info = _result_mapping(records[alias], f"backend_info.{alias}")
        _result_keys(
            info,
            f"backend_info.{alias}",
            {"bitstream_format", "config", "name", "revision", "version"},
        )
        for key in ("bitstream_format", "name", "revision", "version"):
            if not isinstance(info[key], str) or not info[key]:
                raise ValueError(f"backend_info.{alias}.{key} must be nonempty")
        _result_mapping(info["config"], f"backend_info.{alias}.config")
        _finite_json(info["config"], f"backend_info.{alias}.config")
        result[alias] = dict(info)
    return result


def _validate_protocol(value: Any, trace_samples: int) -> dict[str, Any]:
    protocol = _result_mapping(value, "protocol")
    _result_keys(
        protocol,
        "protocol",
        {
            "clock",
            "decode_payload_preparation",
            "operations",
            "repetitions_per_sample",
            "samples_per_backend_operation",
            "schedule",
            "stream_order",
            "synchronization",
            "table_preparation",
            "timed_unit",
            "warmup",
        },
    )
    operations = protocol["operations"]
    if (
        not isinstance(operations, list)
        or not operations
        or len(set(operations)) != len(operations)
        or any(item not in {"encode", "decode"} for item in operations)
    ):
        raise ValueError("protocol.operations is invalid")
    expected_strings = {
        "clock": "perf_counter_ns",
        "decode_payload_preparation": "outside timing",
        "schedule": "alternating",
        "stream_order": "recorded",
        "synchronization": "backend hook around timed span",
        "table_preparation": "outside timing",
        "timed_unit": "sample",
    }
    for key, expected in expected_strings.items():
        if protocol[key] != expected:
            raise ValueError(f"protocol.{key} is unsupported")
    _result_int(protocol["warmup"], "protocol.warmup")
    repetitions = _result_int(
        protocol["repetitions_per_sample"],
        "protocol.repetitions_per_sample",
        1,
    )
    recorded_samples = _result_int(
        protocol["samples_per_backend_operation"],
        "protocol.samples_per_backend_operation",
        1,
    )
    if recorded_samples != repetitions * trace_samples:
        raise ValueError("protocol sample count is inconsistent")
    return dict(protocol)


def _summary_equal(
    recorded: Mapping[str, Any],
    expected: Mapping[str, Any],
    name: str,
) -> None:
    _result_keys(recorded, name, set(expected))
    for key, expected_value in expected.items():
        value = recorded[key]
        if key == "sample_cov":
            sample_cov = _result_mapping(value, f"{name}.sample_cov")
            if set(sample_cov) != set(expected_value):
                raise ValueError(f"{name}.sample_cov keys are inconsistent")
            for sample_id, expected_cov in expected_value.items():
                actual_cov = _result_number(
                    sample_cov[sample_id],
                    f"{name}.sample_cov.{sample_id}",
                )
                if not math.isclose(
                    actual_cov, expected_cov, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise ValueError(f"{name}.sample_cov is inconsistent")
        elif isinstance(expected_value, int):
            if value != expected_value or isinstance(value, bool):
                raise ValueError(f"{name}.{key} is inconsistent")
        else:
            actual = _result_number(value, f"{name}.{key}")
            if not math.isclose(
                actual,
                float(expected_value),
                rel_tol=1e-12,
                abs_tol=1e-9,
            ):
                raise ValueError(f"{name}.{key} is inconsistent")


def _validate_verification(
    value: Any,
    trace_hash: str,
    trace_symbols: int,
    aliases: set[str],
    backend_info: Mapping[str, Any],
    raw: Sequence[Mapping[str, Any]],
    operations: Sequence[str],
) -> None:
    verification = _result_mapping(value, "verification")
    _result_keys(
        verification,
        "verification",
        {
            "backend_info",
            "backends",
            "pairwise",
            "passed",
            "schema",
            "trace",
            "version",
        },
    )
    if (
        verification["schema"] != "eec.verify"
        or _result_int(verification["version"], "verification.version", 1) != 1
        or verification["passed"] is not True
    ):
        raise ValueError("verification status is invalid")
    verification_trace = _result_mapping(verification["trace"], "verification.trace")
    _result_keys(verification_trace, "verification.trace", {"content_sha256"})
    if verification_trace["content_sha256"] != trace_hash:
        raise ValueError("verification trace hash is inconsistent")
    if verification["backend_info"] != backend_info:
        raise ValueError("verification backend_info is inconsistent")
    backends = _result_mapping(verification["backends"], "verification.backends")
    if set(backends) != aliases:
        raise ValueError("verification backend aliases are inconsistent")
    stream_counts: set[int] = set()
    for alias, value_record in backends.items():
        record = _result_mapping(value_record, f"verification.backends.{alias}")
        _result_keys(
            record,
            f"verification.backends.{alias}",
            {
                "bytes",
                "reference_decodes",
                "reference_matches",
                "streams",
                "symbols",
            },
        )
        streams = _result_int(
            record["streams"], f"verification.backends.{alias}.streams", 1
        )
        stream_counts.add(streams)
        symbols = _result_int(
            record["symbols"], f"verification.backends.{alias}.symbols", 1
        )
        if symbols != trace_symbols:
            raise ValueError("verification symbol count is inconsistent")
        byte_count = _result_int(
            record["bytes"], f"verification.backends.{alias}.bytes", 1
        )
        expected_bytes = sum(
            row["bytes"]
            for row in raw
            if row["backend"] == alias
            and row["operation"] == operations[0]
            and row["iteration"] == 0
        )
        if byte_count != expected_bytes:
            raise ValueError("verification byte count is inconsistent")
        reference_matches = _result_int(
            record["reference_matches"],
            f"verification.backends.{alias}.reference_matches",
        )
        reference_decodes = _result_int(
            record["reference_decodes"],
            f"verification.backends.{alias}.reference_decodes",
        )
        if reference_matches > streams or reference_decodes != reference_matches:
            raise ValueError("verification reference counts are inconsistent")
    if len(stream_counts) != 1:
        raise ValueError("verification stream counts are inconsistent")
    stream_count = next(iter(stream_counts))
    pairwise = verification["pairwise"]
    if not isinstance(pairwise, list):
        raise ValueError("verification.pairwise must be an array")
    expected_pairs = len(aliases) * (len(aliases) - 1) // 2
    if len(pairwise) != expected_pairs:
        raise ValueError("verification pairwise count is inconsistent")
    seen_pairs: set[frozenset[str]] = set()
    for index, value_record in enumerate(pairwise):
        record = _result_mapping(value_record, f"verification.pairwise[{index}]")
        _result_keys(
            record,
            f"verification.pairwise[{index}]",
            {
                "byte_matches",
                "cross_decodes",
                "left",
                "right",
                "same_format",
            },
        )
        if (
            record["left"] not in aliases
            or record["right"] not in aliases
            or record["left"] == record["right"]
            or not isinstance(record["same_format"], bool)
        ):
            raise ValueError("verification pairwise record is invalid")
        pair = frozenset((record["left"], record["right"]))
        if pair in seen_pairs:
            raise ValueError("verification pairwise records are duplicated")
        seen_pairs.add(pair)
        same_format = (
            backend_info[record["left"]]["bitstream_format"]
            == backend_info[record["right"]]["bitstream_format"]
        )
        if record["same_format"] is not same_format:
            raise ValueError("verification pairwise format is inconsistent")
        byte_matches = _result_int(
            record["byte_matches"],
            f"verification.pairwise[{index}].byte_matches",
        )
        cross_decodes = _result_int(
            record["cross_decodes"],
            f"verification.pairwise[{index}].cross_decodes",
        )
        if byte_matches != (stream_count if same_format else 0) or cross_decodes != (
            stream_count * 2 if same_format else 0
        ):
            raise ValueError("verification pairwise counts are inconsistent")


def _validate_benchmark_result(
    value: Mapping[str, Any],
) -> dict[str, Any]:
    result = _result_mapping(value, "result")
    _result_keys(
        result,
        "result",
        {
            "backend_artifacts",
            "backend_info",
            "command",
            "created_utc",
            "environment",
            "noise_gate",
            "protocol",
            "raw",
            "schema",
            "summaries",
            "trace",
            "verification",
            "version",
        },
    )
    _finite_json(result, "result")
    version = _result_int(result["version"], "version", 1)
    if result["schema"] != "eec.benchmark" or version != 1:
        raise ValueError("unsupported benchmark result schema")
    created = result["created_utc"]
    if not isinstance(created, str):
        raise ValueError("created_utc must be a timestamp")
    try:
        parsed_created = datetime.fromisoformat(created)
    except ValueError as error:
        raise ValueError("created_utc must be an ISO timestamp") from error
    if parsed_created.tzinfo is None:
        raise ValueError("created_utc must include a timezone")
    trace = _result_mapping(result["trace"], "trace")
    _result_keys(
        trace,
        "trace",
        {"content_sha256", "manifest_sha256", "samples", "symbols"},
    )
    trace_hash = _result_hash(trace["content_sha256"], "trace.content_sha256")
    _result_hash(trace["manifest_sha256"], "trace.manifest_sha256")
    trace_samples = _result_int(trace["samples"], "trace.samples", 1)
    trace_symbols = _result_int(trace["symbols"], "trace.symbols", 1)
    summaries = _result_mapping(result["summaries"], "summaries")
    if not summaries or any(
        not isinstance(alias, str) or not alias for alias in summaries
    ):
        raise ValueError("summaries must use nonempty backend aliases")
    aliases = set(summaries)
    backend_info = _validate_backend_info(result["backend_info"], aliases)
    artifacts = _result_mapping(result["backend_artifacts"], "backend_artifacts")
    if set(artifacts) != aliases:
        raise ValueError("backend_artifacts aliases are inconsistent")
    for alias, artifact in artifacts.items():
        if artifact is not None:
            _result_hash(artifact, f"backend_artifacts.{alias}")
    protocol = _validate_protocol(result["protocol"], trace_samples)
    operations = protocol["operations"]
    command = result["command"]
    if (
        not isinstance(command, list)
        or not command
        or any(not isinstance(item, str) for item in command)
    ):
        raise ValueError("command must be a nonempty string array")
    environment = _validate_environment(result["environment"])
    raw = result["raw"]
    if not isinstance(raw, list) or not raw:
        raise ValueError("raw must be a nonempty array")
    repetitions = protocol["repetitions_per_sample"]
    expected_rows = len(aliases) * len(operations) * repetitions * trace_samples
    if len(raw) != expected_rows:
        raise ValueError("raw row count is inconsistent")
    seen: set[tuple[str, str, int, str]] = set()
    sample_ids: set[str] = set()
    sample_symbols: dict[str, int] = {}
    sample_bytes: dict[tuple[str, str], int] = {}
    normalized_rows: list[dict[str, Any]] = []
    for index, value_record in enumerate(raw):
        row = _result_mapping(value_record, f"raw[{index}]")
        _result_keys(
            row,
            f"raw[{index}]",
            {
                "backend",
                "bytes",
                "elapsed_ns",
                "iteration",
                "operation",
                "sample_id",
                "symbols",
            },
        )
        alias = row["backend"]
        operation = row["operation"]
        sample_id = row["sample_id"]
        if alias not in aliases or operation not in operations:
            raise ValueError(f"raw[{index}] uses an unknown alias or operation")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"raw[{index}].sample_id is invalid")
        iteration = _result_int(row["iteration"], f"raw[{index}].iteration")
        if iteration >= repetitions:
            raise ValueError(f"raw[{index}].iteration is out of range")
        elapsed_ns = _result_int(row["elapsed_ns"], f"raw[{index}].elapsed_ns", 1)
        symbols = _result_int(
            row["symbols"],
            f"raw[{index}].symbols",
            1,
            trace_symbols,
        )
        byte_count = _result_int(row["bytes"], f"raw[{index}].bytes", 1)
        identity = (alias, operation, iteration, sample_id)
        if identity in seen:
            raise ValueError("raw rows contain duplicate measurements")
        seen.add(identity)
        sample_ids.add(sample_id)
        previous_symbols = sample_symbols.setdefault(sample_id, symbols)
        if previous_symbols != symbols:
            raise ValueError("raw sample symbol counts are inconsistent")
        previous_bytes = sample_bytes.setdefault((alias, sample_id), byte_count)
        if previous_bytes != byte_count:
            raise ValueError("raw sample byte counts are inconsistent")
        normalized_rows.append(
            {
                "backend": alias,
                "operation": operation,
                "iteration": iteration,
                "sample_id": sample_id,
                "elapsed_ns": elapsed_ns,
                "symbols": symbols,
                "bytes": byte_count,
            }
        )
    if len(sample_ids) != trace_samples:
        raise ValueError("raw sample ids are inconsistent with trace metadata")
    if sum(sample_symbols.values()) != trace_symbols:
        raise ValueError("raw symbol counts are inconsistent with trace metadata")
    for alias in aliases:
        alias_summaries = _result_mapping(summaries[alias], f"summaries.{alias}")
        if set(alias_summaries) != set(operations):
            raise ValueError(f"summaries.{alias} operations are inconsistent")
        for operation in operations:
            rows = [
                row
                for row in normalized_rows
                if row["backend"] == alias and row["operation"] == operation
            ]
            recorded = _result_mapping(
                alias_summaries[operation],
                f"summaries.{alias}.{operation}",
            )
            _summary_equal(
                recorded,
                _summary(rows),
                f"summaries.{alias}.{operation}",
            )
    noise_gate = _result_mapping(result["noise_gate"], "noise_gate")
    _result_keys(
        noise_gate,
        "noise_gate",
        {"failures", "metric", "passed", "threshold"},
    )
    if noise_gate["metric"] != "max-within-sample-cov":
        raise ValueError("noise_gate.metric is unsupported")
    threshold = noise_gate["threshold"]
    if threshold is not None:
        threshold = _result_number(threshold, "noise_gate.threshold")
    failures = noise_gate["failures"]
    if not isinstance(failures, list):
        raise ValueError("noise_gate.failures must be an array")
    expected_failures = {
        (alias, operation, summaries[alias][operation]["cov"])
        for alias in aliases
        for operation in operations
        if threshold is not None and summaries[alias][operation]["cov"] > threshold
    }
    recorded_failures: set[tuple[str, str, float]] = set()
    for index, value_record in enumerate(failures):
        failure = _result_mapping(value_record, f"noise_gate.failures[{index}]")
        _result_keys(
            failure,
            f"noise_gate.failures[{index}]",
            {"backend", "cov", "operation"},
        )
        if failure["backend"] not in aliases or failure["operation"] not in operations:
            raise ValueError("noise_gate failure uses an unknown value")
        cov = _result_number(failure["cov"], f"noise_gate.failures[{index}].cov")
        recorded_failures.add((failure["backend"], failure["operation"], cov))
    if recorded_failures != expected_failures:
        raise ValueError("noise_gate.failures are inconsistent")
    if noise_gate["passed"] is not (not expected_failures):
        raise ValueError("noise_gate.passed is inconsistent")
    _validate_verification(
        result["verification"],
        trace_hash,
        trace_symbols,
        aliases,
        backend_info,
        normalized_rows,
        operations,
    )
    return {
        "trace": dict(trace),
        "aliases": aliases,
        "operations": list(operations),
        "protocol": protocol,
        "environment": environment,
        "summaries": summaries,
        "noise_passed": noise_gate["passed"],
    }


def _select_backend(
    summaries: Mapping[str, Any],
    requested: str | None,
) -> str:
    if requested is not None:
        if requested not in summaries:
            raise ValueError(f"backend {requested} is not in result")
        return requested
    if len(summaries) != 1:
        raise ValueError("select a backend explicitly for multi-backend results")
    return next(iter(summaries))


def compare_results(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    backend_left: str | None = None,
    backend_right: str | None = None,
) -> dict[str, Any]:
    left_validated = _validate_benchmark_result(left)
    right_validated = _validate_benchmark_result(right)
    if not left_validated["noise_passed"] or not right_validated["noise_passed"]:
        raise ValueError("cannot compare results that failed their noise gate")
    if left_validated["trace"] != right_validated["trace"]:
        raise ValueError("results use different trace content")
    if left_validated["protocol"] != right_validated["protocol"]:
        raise ValueError("results use different benchmark protocols")
    if left_validated["operations"] != right_validated["operations"]:
        raise ValueError("results use different operations")
    if left_validated["environment"] != right_validated["environment"]:
        raise ValueError("results use different environments")
    left_alias = _select_backend(left_validated["summaries"], backend_left)
    right_alias = _select_backend(right_validated["summaries"], backend_right)
    left_summaries = left["summaries"][left_alias]
    right_summaries = right["summaries"][right_alias]
    comparisons: dict[str, Any] = {}
    for operation in left_validated["operations"]:
        a = left_summaries[operation]
        b = right_summaries[operation]
        comparisons[operation] = {
            "left_median_ns": a["median_ns"],
            "right_median_ns": b["median_ns"],
            "speedup": a["median_ns"] / b["median_ns"],
            "left_cov": a["cov"],
            "right_cov": b["cov"],
            "byte_ratio": b["bytes"] / a["bytes"],
        }
    return {
        "schema": "eec.compare",
        "version": 1,
        "trace": {"content_sha256": left_validated["trace"]["content_sha256"]},
        "left_backend": left_alias,
        "right_backend": right_alias,
        "operations": comparisons,
    }
