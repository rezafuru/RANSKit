from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import stat
from bisect import bisect_left
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from types import TracebackType
from typing import Any, Self, TypeAlias

import numpy as np
import numpy.typing as npt

Int32Array: TypeAlias = npt.NDArray[np.int32]

SCHEMA = "eec.trace"
VERSION = 1
ARRAYS_NAME = "arrays.i32le"
STREAMS_NAME = "streams.bin"
MANIFEST_NAME = "manifest.json"
DEFAULT_CONTRACT = "indexed-cdf-offset-sentinel-v1"
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_ARRAYS_BYTES = 16 * 1024 * 1024 * 1024
MAX_STREAMS_BYTES = 4 * 1024 * 1024 * 1024
MAX_REFERENCE_BYTES = 256 * 1024 * 1024


class TraceError(ValueError):
    pass


@dataclass(frozen=True)
class Table:
    id: str
    precision_bits: int
    contract: str
    cdf: tuple[Int32Array, ...]
    lengths: Int32Array
    offsets: Int32Array
    label: str | None

    @property
    def rows(self) -> int:
        return len(self.cdf)


@dataclass(frozen=True)
class Stream:
    ordinal: int
    role: str | None
    table_id: str
    symbols: Int32Array
    indexes: Int32Array
    reference: bytes | None
    bitstream_format: str | None


@dataclass(frozen=True)
class Sample:
    id: str
    denominators: Mapping[str, int]
    metadata: Mapping[str, Any]
    streams: tuple[Stream, ...]


@dataclass(frozen=True)
class Trace:
    path: Path
    content_sha256: str
    manifest_sha256: str
    provenance: Mapping[str, Any]
    tables: Mapping[str, Table]
    samples: tuple[Sample, ...]
    manifest: Mapping[str, Any]


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _duplicate_key(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise TraceError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise TraceError(f"invalid JSON number {value}")


def _load_json(payload: bytes, name: str) -> Any:
    try:
        text = payload.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_duplicate_key,
            parse_constant=_invalid_constant,
        )
    except (RecursionError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TraceError(f"invalid {name}") from error


def _same_file(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_dev,
        left.st_ino,
        left.st_mode,
        left.st_size,
        left.st_mtime_ns,
        left.st_ctime_ns,
    ) == (
        right.st_dev,
        right.st_ino,
        right.st_mode,
        right.st_size,
        right.st_mtime_ns,
        right.st_ctime_ns,
    )


def _open_trace_directory(root: Path) -> tuple[int | None, os.stat_result]:
    if os.open not in os.supports_dir_fd:
        try:
            details = os.lstat(root)
        except FileNotFoundError as error:
            raise TraceError("trace directory does not exist") from error
        if stat.S_ISLNK(details.st_mode):
            raise TraceError("trace directory must not be a symbolic link")
        if not stat.S_ISDIR(details.st_mode):
            raise TraceError("trace path is not a directory")
        return None, details
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    flags |= getattr(os, "O_DIRECTORY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow:
        try:
            if stat.S_ISLNK(os.lstat(root).st_mode):
                raise TraceError("trace directory must not be a symbolic link")
        except FileNotFoundError as error:
            raise TraceError("trace directory does not exist") from error
    descriptor: int | None = None
    transferred = False
    try:
        try:
            descriptor = os.open(root, flags | nofollow)
            details = os.fstat(descriptor)
        except OSError as error:
            raise TraceError("cannot open trace directory") from error
        if not stat.S_ISDIR(details.st_mode):
            raise TraceError("trace path is not a directory")
        transferred = True
        return descriptor, details
    finally:
        if descriptor is not None and not transferred:
            os.close(descriptor)


def _open_regular(
    root_descriptor: int | None,
    root_details: os.stat_result,
    root: Path,
    name: str,
    maximum_bytes: int,
) -> tuple[int, os.stat_result]:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    descriptor: int | None = None
    transferred = False
    try:
        try:
            if root_descriptor is not None:
                descriptor = os.open(name, flags | nofollow, dir_fd=root_descriptor)
            else:
                if not _same_file(root_details, os.lstat(root)):
                    raise TraceError("trace directory changed while opening")
                path = root / name
                before = os.lstat(path)
                if stat.S_ISLNK(before.st_mode):
                    raise TraceError(f"{name} must not be a symbolic link")
                descriptor = os.open(path, flags | nofollow)
                after = os.fstat(descriptor)
                if not _same_file(before, after):
                    raise TraceError(f"{name} changed while opening")
                if not _same_file(root_details, os.lstat(root)):
                    raise TraceError("trace directory changed while opening")
        except FileNotFoundError as error:
            raise TraceError(f"missing {name}") from error
        except OSError as error:
            raise TraceError(f"cannot open {name}") from error
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode):
            raise TraceError(f"{name} must be a regular file")
        if details.st_size < 0 or details.st_size > maximum_bytes:
            raise TraceError(f"{name} exceeds the size limit")
        transferred = True
        return descriptor, details
    finally:
        if descriptor is not None and not transferred:
            os.close(descriptor)


def _read_at(descriptor: int, offset: int, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    position = offset
    while remaining:
        if hasattr(os, "pread"):
            chunk = os.pread(descriptor, min(remaining, 1024 * 1024), position)
        else:
            duplicate = os.dup(descriptor)
            try:
                os.lseek(duplicate, position, os.SEEK_SET)
                chunk = os.read(duplicate, min(remaining, 1024 * 1024))
            finally:
                os.close(duplicate)
        if not chunk:
            raise TraceError("file changed while reading")
        chunks.append(chunk)
        position += len(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _sha256_fd(descriptor: int, size: int) -> str:
    digest = hashlib.sha256()
    position = 0
    while position < size:
        count = min(size - position, 1024 * 1024)
        chunk = _read_at(descriptor, position, count)
        digest.update(chunk)
        position += len(chunk)
    return f"sha256:{digest.hexdigest()}"


def _absolute_path(value: str) -> bool:
    return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()


def _validate_public_metadata(value: Any, location: str) -> None:
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise TraceError(f"{location} is not valid UTF-8") from error
        if _absolute_path(value):
            raise TraceError(f"{location} contains an absolute path")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TraceError(f"{location} must be finite")
        return
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TraceError(f"{location} has a non-string key")
            _validate_public_metadata(item, f"{location}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_public_metadata(item, f"{location}[{index}]")
        return
    raise TraceError(f"{location} is not JSON-compatible")


def _require_keys(
    value: Mapping[str, Any],
    name: str,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    keys = set(value)
    missing = required - keys
    extra = keys - required - (optional or set())
    if missing:
        raise TraceError(f"{name} is missing {min(missing)}")
    if extra:
        raise TraceError(f"{name} has unknown field {min(extra)}")


def _i32(values: Any, name: str) -> Int32Array:
    source = np.asarray(values)
    if source.dtype.kind not in "iu":
        raise TraceError(f"{name} must contain non-boolean integers")
    if source.size:
        low = int(source.min())
        high = int(source.max())
        if low < np.iinfo(np.int32).min or high > np.iinfo(np.int32).max:
            raise TraceError(f"{name} is outside int32 range")
    return np.ascontiguousarray(source, dtype="<i4").reshape(-1)


def _table_arrays(
    cdf: Any,
    lengths: Any,
    offsets: Any,
    precision_bits: int,
) -> tuple[Int32Array, Int32Array, Int32Array]:
    lens = _i32(lengths, "lengths")
    offs = _i32(offsets, "offsets")
    if lens.size == 0 or lens.size != offs.size:
        raise TraceError("lengths and offsets must have the same nonzero size")
    if not isinstance(precision_bits, int) or isinstance(precision_bits, bool):
        raise TraceError("precision_bits must be an integer")
    if precision_bits <= 0 or precision_bits > 30:
        raise TraceError("precision_bits must be in [1, 30]")
    rows: list[Int32Array] = []
    if isinstance(cdf, np.ndarray) and cdf.ndim == 2:
        source_rows: Sequence[Any] = [cdf[index] for index in range(cdf.shape[0])]
    else:
        source_rows = list(cdf)
    if len(source_rows) != lens.size:
        raise TraceError("CDF row count does not match lengths")
    terminal = 1 << precision_bits
    for index, (source, length) in enumerate(zip(source_rows, lens.tolist())):
        if length < 3:
            raise TraceError(f"CDF row {index} has length below 3")
        row = _i32(source, f"CDF row {index}")
        if row.size < length:
            raise TraceError(f"CDF row {index} is shorter than its declared length")
        row = row[:length]
        if int(row[0]) != 0 or int(row[-1]) != terminal:
            raise TraceError(f"CDF row {index} has invalid endpoints")
        if np.any(row[1:] <= row[:-1]):
            raise TraceError(f"CDF row {index} is not strictly increasing")
        rows.append(row)
    return np.concatenate(rows), lens, offs


def _table_id(
    cdf: Int32Array,
    lengths: Int32Array,
    offsets: Int32Array,
    precision_bits: int,
    contract: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"eec.table.v1\0")
    digest.update(int(precision_bits).to_bytes(4, "little", signed=False))
    digest.update(contract.encode("utf-8"))
    digest.update(b"\0")
    digest.update(lengths.tobytes())
    digest.update(offsets.tobytes())
    digest.update(cdf.tobytes())
    return f"sha256:{digest.hexdigest()}"


def _segment(byte_offset: int, count: int) -> dict[str, int]:
    return {"byte_offset": byte_offset, "count": count}


class _SampleWriter:
    def __init__(
        self,
        writer: TraceWriter,
        sample_id: str,
        denominators: Mapping[str, int] | None,
        metadata: Mapping[str, Any] | None,
    ) -> None:
        self._writer = writer
        self._closed = False
        den = dict(denominators or {})
        meta = dict(metadata or {})
        _validate_public_metadata(den, "sample.denominators")
        _validate_public_metadata(meta, "sample.metadata")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in den.values()
        ):
            raise TraceError("sample denominators must be positive integers")
        self._record: dict[str, Any] = {
            "id": sample_id,
            "denominators": den,
            "metadata": meta,
            "streams": [],
        }

    def add_stream(
        self,
        table_id: str,
        symbols: Any,
        indexes: Any,
        *,
        role: str | None = None,
        reference: bytes | bytearray | memoryview | None = None,
        bitstream_format: str | None = None,
    ) -> None:
        if self._closed:
            raise TraceError("sample is already closed")
        if table_id not in self._writer._table_records:
            raise TraceError(f"unknown table {table_id}")
        sym = _i32(symbols, "symbols")
        idx = _i32(indexes, "indexes")
        if sym.size != idx.size:
            raise TraceError("symbols and indexes must have equal length")
        if sym.size == 0:
            raise TraceError("streams must contain at least one symbol")
        rows = self._writer._table_records[table_id]["rows"]
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= rows):
            raise TraceError("indexes reference an unknown CDF row")
        if role is not None and (not isinstance(role, str) or not role):
            raise TraceError("role must be a nonempty string")
        if role is not None:
            _validate_public_metadata(role, "stream.role")
        sym_ref = self._writer._write_i32(sym)
        idx_ref = self._writer._write_i32(idx)
        record: dict[str, Any] = {
            "ordinal": len(self._record["streams"]),
            "role": role,
            "table": table_id,
            "symbols": sym_ref,
            "indexes": idx_ref,
        }
        if reference is not None:
            if not isinstance(bitstream_format, str) or not bitstream_format:
                raise TraceError("bitstream_format is required with reference bytes")
            _validate_public_metadata(bitstream_format, "stream.bitstream_format")
            try:
                reference_size = memoryview(reference).nbytes
            except TypeError as error:
                raise TraceError("reference must be bytes-like") from error
            if reference_size > MAX_REFERENCE_BYTES:
                raise TraceError("reference exceeds the size limit")
            payload = bytes(reference)
            record["reference"] = {
                **self._writer._write_bytes(payload),
                "bitstream_format": bitstream_format,
            }
        elif bitstream_format is not None:
            raise TraceError("bitstream_format requires reference bytes")
        self._record["streams"].append(record)

    def close(self) -> None:
        if self._closed:
            return
        if not self._record["streams"]:
            raise TraceError("samples must contain at least one stream")
        self._closed = True
        self._writer._finish_sample(self._record)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()


class TraceWriter:
    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        if self.path.suffix != ".eect":
            raise TraceError("trace path must end in .eect")
        if self.path.exists():
            raise TraceError(f"trace path already exists: {self.path}")
        self.provenance = dict(provenance or {})
        _validate_public_metadata(self.provenance, "provenance")
        self.path.mkdir(parents=True)
        try:
            self._arrays = (self.path / ARRAYS_NAME).open("wb")
            self._streams = (self.path / STREAMS_NAME).open("wb")
        except BaseException:
            arrays = getattr(self, "_arrays", None)
            if arrays is not None:
                arrays.close()
            shutil.rmtree(self.path)
            raise
        self._table_records: dict[str, dict[str, Any]] = {}
        self._samples: list[dict[str, Any]] = []
        self._sample_ids: set[str] = set()
        self._open_sample = False
        self._closed = False

    def _write_i32(self, array: Int32Array) -> dict[str, int]:
        byte_offset = self._arrays.tell()
        payload = array.astype("<i4", copy=False).tobytes()
        if byte_offset > MAX_ARRAYS_BYTES - len(payload):
            raise TraceError("arrays blob exceeds the size limit")
        self._arrays.write(payload)
        return _segment(byte_offset, int(array.size))

    def _write_bytes(self, payload: bytes) -> dict[str, int]:
        byte_offset = self._streams.tell()
        if byte_offset > MAX_STREAMS_BYTES - len(payload):
            raise TraceError("streams blob exceeds the size limit")
        self._streams.write(payload)
        return _segment(byte_offset, len(payload))

    def add_table(
        self,
        cdf: Any,
        lengths: Any,
        offsets: Any,
        *,
        precision_bits: int,
        contract: str = DEFAULT_CONTRACT,
        label: str | None = None,
    ) -> str:
        if self._open_sample:
            raise TraceError("tables must be added outside samples")
        if self._closed:
            raise TraceError("trace is already closed")
        if contract != DEFAULT_CONTRACT:
            raise TraceError(f"unsupported contract {contract}")
        if label is not None and (not isinstance(label, str) or not label):
            raise TraceError("label must be a nonempty string")
        if label is not None:
            _validate_public_metadata(label, "table.label")
        flat, lens, offs = _table_arrays(cdf, lengths, offsets, precision_bits)
        table_id = _table_id(flat, lens, offs, precision_bits, contract)
        if table_id in self._table_records:
            return table_id
        record = {
            "id": table_id,
            "label": label,
            "contract": contract,
            "precision_bits": precision_bits,
            "rows": int(lens.size),
            "cdf": {
                **self._write_i32(flat),
                "layout": "trimmed-rows-concatenated",
            },
            "lengths": self._write_i32(lens),
            "offsets": self._write_i32(offs),
        }
        self._table_records[table_id] = record
        return table_id

    def sample(
        self,
        sample_id: str,
        *,
        denominators: Mapping[str, int] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> _SampleWriter:
        if self._closed:
            raise TraceError("trace is already closed")
        if self._open_sample:
            raise TraceError("another sample is open")
        if not isinstance(sample_id, str) or not sample_id:
            raise TraceError("sample id must be a nonempty string")
        _validate_public_metadata(sample_id, "sample.id")
        if sample_id in self._sample_ids:
            raise TraceError(f"duplicate sample id {sample_id}")
        sample = _SampleWriter(self, sample_id, denominators, metadata)
        self._open_sample = True
        return sample

    def _finish_sample(self, record: dict[str, Any]) -> None:
        if not self._open_sample:
            raise TraceError("no sample is open")
        self._open_sample = False
        self._sample_ids.add(record["id"])
        self._samples.append(record)

    def close(self) -> None:
        if self._closed:
            return
        if self._open_sample:
            self._discard()
            raise TraceError("cannot close trace with an open sample")
        if not self._table_records:
            self._discard()
            raise TraceError("trace must contain at least one table")
        if not self._samples:
            self._discard()
            raise TraceError("trace must contain at least one sample")
        self._closed = True
        try:
            self._arrays.close()
            self._streams.close()
            arrays_path = self.path / ARRAYS_NAME
            streams_path = self.path / STREAMS_NAME
            arrays_sha = _sha256_file(arrays_path)
            streams_sha = _sha256_file(streams_path)
            content = {
                "contracts": {
                    DEFAULT_CONTRACT: {
                        "cdf_semantics": "integer-prefix",
                        "symbol_mapping": "offset-with-terminal-sentinel",
                    }
                },
                "tables": list(self._table_records.values()),
                "samples": self._samples,
            }
            content_digest = hashlib.sha256()
            content_digest.update(b"eec.trace.v1\0")
            content_digest.update(_json_bytes(content))
            content_digest.update(arrays_sha.encode("ascii"))
            content_digest.update(streams_sha.encode("ascii"))
            manifest = {
                "schema": SCHEMA,
                "version": VERSION,
                "content_sha256": f"sha256:{content_digest.hexdigest()}",
                "storage": {
                    "arrays": {
                        "path": ARRAYS_NAME,
                        "dtype": "int32",
                        "byte_order": "little",
                        "bytes": arrays_path.stat().st_size,
                        "sha256": arrays_sha,
                    },
                    "streams": {
                        "path": STREAMS_NAME,
                        "bytes": streams_path.stat().st_size,
                        "sha256": streams_sha,
                    },
                },
                **content,
                "provenance": self.provenance,
            }
            manifest_payload = (
                json.dumps(
                    manifest,
                    allow_nan=False,
                    indent=2,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
            if len(manifest_payload) > MAX_MANIFEST_BYTES:
                raise TraceError("manifest exceeds the size limit")
            (self.path / MANIFEST_NAME).write_bytes(manifest_payload)
        except BaseException:
            self._discard()
            raise

    def _discard(self) -> None:
        self._closed = True
        for handle in (self._arrays, self._streams):
            if not handle.closed:
                handle.close()
        shutil.rmtree(self.path)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
        else:
            self._discard()


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TraceError(f"{name} must be an object")
    return value


def _require_int(value: Any, name: str, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise TraceError(f"{name} must be an integer >= {minimum}")
    return value


class _ArraySnapshots:
    def __init__(self, descriptor: int, arrays_bytes: int) -> None:
        self._descriptor = descriptor
        self._arrays_bytes = arrays_bytes
        self._copied_bytes = 0
        self._intervals: list[tuple[int, int]] = []
        self._snapshots: dict[tuple[int, int], Int32Array] = {}

    def read(self, reference: Any, name: str) -> Int32Array:
        ref = _require_mapping(reference, name)
        byte_offset = _require_int(ref.get("byte_offset"), f"{name}.byte_offset")
        count = _require_int(ref.get("count"), f"{name}.count")
        _require_keys(ref, name, {"byte_offset", "count"})
        if byte_offset % 4:
            raise TraceError(f"{name}.byte_offset is not int32-aligned")
        if count > MAX_ARRAYS_BYTES // 4:
            raise TraceError(f"{name}.count exceeds the size limit")
        byte_count = count * 4
        byte_end = byte_offset + byte_count
        if byte_end > self._arrays_bytes:
            raise TraceError(f"{name} exceeds arrays blob")
        key = (byte_offset, count)
        existing = self._snapshots.get(key)
        if existing is not None:
            return existing
        position = bisect_left(self._intervals, (byte_offset, byte_end))
        if (
            position > 0
            and self._intervals[position - 1][1] > byte_offset
            or position < len(self._intervals)
            and self._intervals[position][0] < byte_end
        ):
            raise TraceError(f"{name} overlaps another arrays segment")
        if self._copied_bytes > MAX_ARRAYS_BYTES - byte_count:
            raise TraceError("array snapshots exceed the size limit")
        payload = _read_at(self._descriptor, byte_offset, byte_count)
        result = np.frombuffer(payload, dtype="<i4")
        self._copied_bytes += byte_count
        self._intervals.insert(position, (byte_offset, byte_end))
        self._snapshots[key] = result
        return result


class _ByteSnapshots:
    def __init__(self, descriptor: int, payload_bytes: int) -> None:
        self._descriptor = descriptor
        self._payload_bytes = payload_bytes
        self._copied_bytes = 0
        self._intervals: list[tuple[int, int]] = []
        self._snapshots: dict[tuple[int, int], bytes] = {}

    def read(self, reference: Any, name: str) -> bytes:
        ref = _require_mapping(reference, name)
        byte_offset = _require_int(ref.get("byte_offset"), f"{name}.byte_offset")
        count = _require_int(ref.get("count"), f"{name}.count")
        _require_keys(
            ref,
            name,
            {"byte_offset", "count", "bitstream_format"},
        )
        if count > MAX_REFERENCE_BYTES:
            raise TraceError(f"{name}.count exceeds the size limit")
        byte_end = byte_offset + count
        if byte_end > self._payload_bytes:
            raise TraceError(f"{name} exceeds streams blob")
        key = (byte_offset, count)
        existing = self._snapshots.get(key)
        if existing is not None:
            return existing
        position = bisect_left(self._intervals, (byte_offset, byte_end))
        if (
            position > 0
            and self._intervals[position - 1][1] > byte_offset
            or position < len(self._intervals)
            and self._intervals[position][0] < byte_end
        ):
            raise TraceError(f"{name} overlaps another streams segment")
        if self._copied_bytes > MAX_STREAMS_BYTES - count:
            raise TraceError("stream snapshots exceed the size limit")
        result = _read_at(self._descriptor, byte_offset, count)
        self._copied_bytes += count
        self._intervals.insert(position, (byte_offset, byte_end))
        self._snapshots[key] = result
        return result


def _validate_blob(
    root_descriptor: int | None,
    root_details: os.stat_result,
    root: Path,
    record: Any,
    expected_name: str,
    maximum_bytes: int,
) -> tuple[int, int, str, os.stat_result]:
    item = _require_mapping(record, f"storage.{expected_name}")
    required = {"path", "bytes", "sha256"}
    if expected_name == ARRAYS_NAME:
        required |= {"dtype", "byte_order"}
    _require_keys(item, f"storage.{expected_name}", required)
    if item.get("path") != expected_name:
        raise TraceError(f"storage path must be {expected_name}")
    descriptor, before = _open_regular(
        root_descriptor,
        root_details,
        root,
        expected_name,
        maximum_bytes,
    )
    transferred = False
    try:
        size = before.st_size
        declared = _require_int(item.get("bytes"), f"storage.{expected_name}.bytes")
        if declared > maximum_bytes:
            raise TraceError(f"{expected_name} exceeds the size limit")
        if size != declared:
            raise TraceError(f"{expected_name} size mismatch")
        digest = item.get("sha256")
        actual_digest = _sha256_fd(descriptor, size)
        if not isinstance(digest, str) or actual_digest != digest:
            raise TraceError(f"{expected_name} hash mismatch")
        if not _same_file(before, os.fstat(descriptor)):
            raise TraceError(f"{expected_name} changed while reading")
        transferred = True
        return descriptor, size, actual_digest, before
    finally:
        if not transferred:
            os.close(descriptor)


def _content_hash(
    manifest: Mapping[str, Any],
    arrays_sha: str,
    streams_sha: str,
) -> str:
    content = {
        "contracts": manifest["contracts"],
        "tables": manifest["tables"],
        "samples": manifest["samples"],
    }
    digest = hashlib.sha256()
    digest.update(b"eec.trace.v1\0")
    digest.update(_json_bytes(content))
    digest.update(arrays_sha.encode("ascii"))
    digest.update(streams_sha.encode("ascii"))
    return f"sha256:{digest.hexdigest()}"


def load_trace(path: str | os.PathLike[str]) -> Trace:
    root = Path(path)
    if root.suffix != ".eect":
        raise TraceError("trace path must end in .eect")
    with ExitStack() as resources:
        root_descriptor, root_details = _open_trace_directory(root)
        if root_descriptor is not None:
            resources.callback(os.close, root_descriptor)
        manifest_descriptor, manifest_details = _open_regular(
            root_descriptor,
            root_details,
            root,
            MANIFEST_NAME,
            MAX_MANIFEST_BYTES,
        )
        resources.callback(os.close, manifest_descriptor)
        manifest_bytes = _read_at(manifest_descriptor, 0, manifest_details.st_size)
        if not _same_file(manifest_details, os.fstat(manifest_descriptor)):
            raise TraceError("manifest.json changed while reading")
        manifest = _require_mapping(
            _load_json(manifest_bytes, MANIFEST_NAME), "manifest"
        )
        _require_keys(
            manifest,
            "manifest",
            {
                "content_sha256",
                "contracts",
                "provenance",
                "samples",
                "schema",
                "storage",
                "tables",
                "version",
            },
        )
        version = manifest.get("version")
        if (
            manifest.get("schema") != SCHEMA
            or not isinstance(version, int)
            or isinstance(version, bool)
            or version != VERSION
        ):
            raise TraceError("unsupported trace schema")
        provenance = _require_mapping(manifest["provenance"], "provenance")
        _validate_public_metadata(provenance, "provenance")
        storage = _require_mapping(manifest.get("storage"), "storage")
        _require_keys(storage, "storage", {"arrays", "streams"})
        (
            arrays_descriptor,
            arrays_bytes,
            arrays_sha,
            arrays_details,
        ) = _validate_blob(
            root_descriptor,
            root_details,
            root,
            storage.get("arrays"),
            ARRAYS_NAME,
            MAX_ARRAYS_BYTES,
        )
        resources.callback(os.close, arrays_descriptor)
        (
            streams_descriptor,
            streams_bytes,
            streams_sha,
            streams_details,
        ) = _validate_blob(
            root_descriptor,
            root_details,
            root,
            storage.get("streams"),
            STREAMS_NAME,
            MAX_STREAMS_BYTES,
        )
        resources.callback(os.close, streams_descriptor)
        stream_snapshots = _ByteSnapshots(streams_descriptor, streams_bytes)
        arrays_record = _require_mapping(storage["arrays"], "storage.arrays")
        if (
            arrays_record.get("dtype") != "int32"
            or arrays_record.get("byte_order") != "little"
        ):
            raise TraceError("unsupported arrays encoding")
        if arrays_bytes == 0 or arrays_bytes % 4:
            raise TraceError("arrays blob is empty or not int32-aligned")
        snapshots = _ArraySnapshots(arrays_descriptor, arrays_bytes)
        contracts = _require_mapping(manifest.get("contracts"), "contracts")
        expected_contracts = {
            DEFAULT_CONTRACT: {
                "cdf_semantics": "integer-prefix",
                "symbol_mapping": "offset-with-terminal-sentinel",
            }
        }
        if contracts != expected_contracts:
            raise TraceError("unsupported trace contract")
        tables: dict[str, Table] = {}
        table_records = manifest.get("tables")
        if not isinstance(table_records, list) or not table_records:
            raise TraceError("trace must contain at least one table")
        for table_index, raw_table in enumerate(table_records):
            record = _require_mapping(raw_table, f"tables[{table_index}]")
            _require_keys(
                record,
                f"tables[{table_index}]",
                {
                    "cdf",
                    "contract",
                    "id",
                    "label",
                    "lengths",
                    "offsets",
                    "precision_bits",
                    "rows",
                },
            )
            table_id = record.get("id")
            contract = record.get("contract")
            label = record.get("label")
            if not isinstance(table_id, str) or not table_id or table_id in tables:
                raise TraceError("table ids must be unique nonempty strings")
            if not isinstance(contract, str) or contract not in contracts:
                raise TraceError(f"table {table_id} has unknown contract")
            if label is not None and (not isinstance(label, str) or not label):
                raise TraceError(f"table {table_id} has invalid label")
            if label is not None:
                _validate_public_metadata(label, f"table {table_id}.label")
            precision_bits = _require_int(
                record.get("precision_bits"),
                f"table {table_id}.precision_bits",
                1,
            )
            if precision_bits > 30:
                raise TraceError(f"table {table_id}.precision_bits must be at most 30")
            rows = _require_int(record.get("rows"), f"table {table_id}.rows", 1)
            cdf_reference = _require_mapping(record.get("cdf"), f"table {table_id}.cdf")
            _require_keys(
                cdf_reference,
                f"table {table_id}.cdf",
                {"byte_offset", "count", "layout"},
            )
            if cdf_reference.get("layout") != "trimmed-rows-concatenated":
                raise TraceError(f"table {table_id}.cdf has unsupported layout")
            cdf_segment = dict(cdf_reference)
            cdf_segment.pop("layout")
            flat = snapshots.read(
                cdf_segment,
                f"table {table_id}.cdf",
            )
            lengths = snapshots.read(
                record.get("lengths"),
                f"table {table_id}.lengths",
            )
            offsets = snapshots.read(
                record.get("offsets"),
                f"table {table_id}.offsets",
            )
            if lengths.size != rows or offsets.size != rows:
                raise TraceError(f"table {table_id} row metadata count mismatch")
            if int(lengths.sum(dtype=np.int64)) != flat.size:
                raise TraceError(f"table {table_id} CDF entry count mismatch")
            terminal = 1 << precision_bits
            cdf_rows: list[Int32Array] = []
            cursor = 0
            for row_index, length in enumerate(lengths.tolist()):
                if length < 3:
                    raise TraceError(f"table {table_id} row {row_index} is too short")
                row = flat[cursor : cursor + length]
                cursor += length
                if int(row[0]) != 0 or int(row[-1]) != terminal:
                    raise TraceError(
                        f"table {table_id} row {row_index} has invalid endpoints"
                    )
                if np.any(row[1:] <= row[:-1]):
                    raise TraceError(
                        f"table {table_id} row {row_index} is not strictly increasing"
                    )
                cdf_rows.append(row)
            rebuilt_id = _table_id(flat, lengths, offsets, precision_bits, contract)
            if rebuilt_id != table_id:
                raise TraceError(f"table {table_id} content hash mismatch")
            tables[table_id] = Table(
                id=table_id,
                precision_bits=precision_bits,
                contract=contract,
                cdf=tuple(cdf_rows),
                lengths=lengths,
                offsets=offsets,
                label=label,
            )
        raw_samples = manifest.get("samples")
        if not isinstance(raw_samples, list) or not raw_samples:
            raise TraceError("trace must contain at least one sample")
        samples: list[Sample] = []
        sample_ids: set[str] = set()
        for sample_index, raw_sample in enumerate(raw_samples):
            record = _require_mapping(raw_sample, f"samples[{sample_index}]")
            _require_keys(
                record,
                f"samples[{sample_index}]",
                {"denominators", "id", "metadata", "streams"},
            )
            sample_id = record.get("id")
            if (
                not isinstance(sample_id, str)
                or not sample_id
                or sample_id in sample_ids
            ):
                raise TraceError("sample ids must be unique nonempty strings")
            _validate_public_metadata(sample_id, f"sample {sample_index}.id")
            sample_ids.add(sample_id)
            denominators = _require_mapping(
                record.get("denominators"),
                f"sample {sample_id}.denominators",
            )
            metadata = _require_mapping(
                record.get("metadata"), f"sample {sample_id}.metadata"
            )
            _validate_public_metadata(denominators, f"sample {sample_id}.denominators")
            _validate_public_metadata(metadata, f"sample {sample_id}.metadata")
            if any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in denominators.values()
            ):
                raise TraceError("sample denominators must be positive integers")
            raw_streams = record.get("streams")
            if not isinstance(raw_streams, list) or not raw_streams:
                raise TraceError(f"sample {sample_id} must contain at least one stream")
            parsed_streams: list[Stream] = []
            for ordinal, raw_stream in enumerate(raw_streams):
                stream_name = f"sample {sample_id}.streams[{ordinal}]"
                stream_record = _require_mapping(raw_stream, stream_name)
                _require_keys(
                    stream_record,
                    stream_name,
                    {"indexes", "ordinal", "role", "symbols", "table"},
                    {"reference"},
                )
                stream_ordinal = _require_int(
                    stream_record.get("ordinal"),
                    f"{stream_name}.ordinal",
                )
                if stream_ordinal != ordinal:
                    raise TraceError(f"sample {sample_id} stream ordinal mismatch")
                table_id = stream_record.get("table")
                role = stream_record.get("role")
                if not isinstance(table_id, str) or table_id not in tables:
                    raise TraceError(f"sample {sample_id} references an unknown table")
                if role is not None and (not isinstance(role, str) or not role):
                    raise TraceError(f"sample {sample_id} stream role is invalid")
                if role is not None:
                    _validate_public_metadata(
                        role, f"sample {sample_id} stream {ordinal}.role"
                    )
                symbols = snapshots.read(
                    stream_record.get("symbols"),
                    f"sample {sample_id} stream {ordinal}.symbols",
                )
                indexes = snapshots.read(
                    stream_record.get("indexes"),
                    f"sample {sample_id} stream {ordinal}.indexes",
                )
                if symbols.size == 0:
                    raise TraceError(f"sample {sample_id} stream {ordinal} is empty")
                if symbols.size != indexes.size:
                    raise TraceError(
                        f"sample {sample_id} stream {ordinal} count mismatch"
                    )
                table = tables[table_id]
                if int(indexes.min()) < 0 or int(indexes.max()) >= table.rows:
                    raise TraceError(
                        f"sample {sample_id} stream {ordinal} index out of range"
                    )
                reference: bytes | None = None
                bitstream_format: str | None = None
                if "reference" in stream_record:
                    reference_map = _require_mapping(
                        stream_record["reference"],
                        f"sample {sample_id} stream {ordinal}.reference",
                    )
                    bitstream_format = reference_map.get("bitstream_format")
                    if not isinstance(bitstream_format, str) or not bitstream_format:
                        raise TraceError(
                            f"sample {sample_id} stream {ordinal} "
                            "has invalid bitstream format"
                        )
                    _validate_public_metadata(
                        bitstream_format,
                        f"sample {sample_id} stream {ordinal}.bitstream_format",
                    )
                    reference = stream_snapshots.read(
                        reference_map,
                        f"sample {sample_id} stream {ordinal}.reference",
                    )
                parsed_streams.append(
                    Stream(
                        ordinal=ordinal,
                        role=role,
                        table_id=table_id,
                        symbols=symbols,
                        indexes=indexes,
                        reference=reference,
                        bitstream_format=bitstream_format,
                    )
                )
            samples.append(
                Sample(
                    id=sample_id,
                    denominators=dict(denominators),
                    metadata=dict(metadata),
                    streams=tuple(parsed_streams),
                )
            )
        expected_content = _content_hash(manifest, arrays_sha, streams_sha)
        if manifest.get("content_sha256") != expected_content:
            raise TraceError("trace content hash mismatch")
        if not _same_file(arrays_details, os.fstat(arrays_descriptor)):
            raise TraceError("arrays.i32le changed while reading")
        if not _same_file(streams_details, os.fstat(streams_descriptor)):
            raise TraceError("streams.bin changed while reading")
        current_root = (
            os.fstat(root_descriptor) if root_descriptor is not None else os.lstat(root)
        )
        if not _same_file(root_details, current_root):
            raise TraceError("trace directory changed while reading")
        manifest_sha = f"sha256:{hashlib.sha256(manifest_bytes).hexdigest()}"
        return Trace(
            path=root,
            content_sha256=expected_content,
            manifest_sha256=manifest_sha,
            provenance=dict(provenance),
            tables=tables,
            samples=tuple(samples),
            manifest=dict(manifest),
        )


def iter_streams(trace: Trace) -> Iterator[tuple[Sample, Stream]]:
    for sample in trace.samples:
        for stream in sample.streams:
            yield sample, stream
