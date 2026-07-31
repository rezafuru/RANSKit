from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

from .trace import Table

BITSTREAM_FORMAT = "rans64-compressai-v1"
Int32Array: TypeAlias = npt.NDArray[np.int32]


def _version() -> str:
    try:
        return importlib.metadata.version("ranskit")
    except importlib.metadata.PackageNotFoundError:
        return "0+local"


def _artifact_revision(path: str | None) -> str:
    if not path:
        return "unknown"
    try:
        candidate = Path(path)
        if not candidate.is_file():
            return "unknown"
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    except OSError:
        return "unknown"
    return f"sha256:{digest}"


def _native_i32(values: Any) -> Int32Array:
    return np.ascontiguousarray(values, dtype=np.int32).reshape(-1)


def _padded_cdf(table: Table) -> Int32Array:
    width = max(int(length) for length in table.lengths)
    cdf = np.zeros((table.rows, width), dtype=np.int32)
    for index, row in enumerate(table.cdf):
        cdf[index, : row.size] = row
    return cdf


def _require_precision(table: Table) -> None:
    if table.precision_bits != 16:
        raise ValueError("built-in backends require 16-bit CDF precision")


class _CorePrepared:
    def __init__(self, coder: Any) -> None:
        self._coder = coder

    def encode(self, symbols: Any, indexes: Any) -> bytes:
        return bytes(self._coder.encode(_native_i32(symbols), _native_i32(indexes)))

    def decode(self, payload: bytes, indexes: Any) -> Int32Array:
        return np.asarray(
            self._coder.decode(payload, _native_i32(indexes)), dtype=np.int32
        ).reshape(-1)


class RansKitBackend:
    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        if options:
            raise ValueError(f"unsupported RANSKit options: {sorted(options)}")
        core = importlib.import_module("ranskit._core")
        self._core = core
        self.artifact_path = getattr(core, "__file__", None)
        revision = _artifact_revision(self.artifact_path)
        self.info = {
            "name": "ranskit.indexed_rans",
            "version": _version(),
            "revision": revision,
            "bitstream_format": BITSTREAM_FORMAT,
            "config": {},
        }

    def prepare(self, table: Table) -> _CorePrepared:
        _require_precision(table)
        native_table = self._core.CdfTable(
            _padded_cdf(table),
            _native_i32(table.lengths),
            _native_i32(table.offsets),
        )
        return _CorePrepared(self._core.IndexedRansCoder(native_table))

    def synchronize(self) -> None:
        return None


class _CompressAiPrepared:
    def __init__(self, table: Table, ans: Any) -> None:
        self._encoder = ans.RansEncoder()
        self._decoder = ans.RansDecoder()
        self._cdf = [row.astype(np.int32).tolist() for row in table.cdf]
        self._lengths = table.lengths.astype(np.int32).tolist()
        self._offsets = table.offsets.astype(np.int32).tolist()

    def encode(self, symbols: Any, indexes: Any) -> bytes:
        return bytes(
            self._encoder.encode_with_indexes(
                _native_i32(symbols).tolist(),
                _native_i32(indexes).tolist(),
                self._cdf,
                self._lengths,
                self._offsets,
            )
        )

    def decode(self, payload: bytes, indexes: Any) -> Int32Array:
        return np.asarray(
            self._decoder.decode_with_indexes(
                payload,
                _native_i32(indexes).tolist(),
                self._cdf,
                self._lengths,
                self._offsets,
            ),
            dtype=np.int32,
        )


class CompressAiBackend:
    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        if options:
            raise ValueError(f"unsupported CompressAI options: {sorted(options)}")
        try:
            ans = importlib.import_module("compressai.ans")
            package_version = importlib.metadata.version("compressai")
        except (
            ImportError,
            OSError,
            importlib.metadata.PackageNotFoundError,
        ) as error:
            raise ImportError(
                "CompressAI is optional. Install it to use the oracle backend"
            ) from error
        try:
            encoder = ans.RansEncoder
            decoder = ans.RansDecoder
        except (AttributeError, OSError) as error:
            raise ImportError("CompressAI entropy coder API is unavailable") from error
        if not callable(encoder) or not callable(decoder):
            raise ImportError("CompressAI entropy coder API is unavailable")
        self._ans = ans
        self.info = {
            "name": "compressai.ans",
            "version": package_version,
            "revision": package_version,
            "bitstream_format": BITSTREAM_FORMAT,
            "config": {},
        }

    def prepare(self, table: Table) -> _CompressAiPrepared:
        _require_precision(table)
        return _CompressAiPrepared(table, self._ans)

    def synchronize(self) -> None:
        return None


def load_backend(spec: str, options: Mapping[str, Any] | None = None) -> Any:
    if spec == "ranskit":
        return RansKitBackend(options)
    if spec == "compressai":
        return CompressAiBackend(options)
    if ":" not in spec:
        raise ValueError("backend must be ranskit, compressai, or module:factory")
    module_name, factory_name = spec.rsplit(":", 1)
    if not module_name or not factory_name:
        raise ValueError("backend factory must be module:factory")
    try:
        module = importlib.import_module(module_name)
    except (ImportError, OSError) as error:
        raise ImportError(f"cannot import backend module {module_name}") from error
    try:
        factory = getattr(module, factory_name, None)
    except OSError as error:
        raise ValueError(f"cannot inspect backend factory: {spec}") from error
    if not callable(factory):
        raise TypeError(f"backend factory is not callable: {spec}")
    try:
        return factory(dict(options or {}))
    except OSError as error:
        raise ValueError(f"backend factory failed during discovery: {spec}") from error
