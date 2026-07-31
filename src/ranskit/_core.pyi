from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

Int32Array: TypeAlias = npt.NDArray[np.int32]
IntInput: TypeAlias = Sequence[int] | Int32Array
BytesInput: TypeAlias = bytes | bytearray | memoryview

class InvalidTableError(ValueError): ...
class InvalidInputError(ValueError): ...
class InvalidBitstreamError(ValueError): ...
class StateError(RuntimeError): ...
class ConcurrentUseError(StateError): ...

class CdfTable:
    def __init__(
        self,
        cdfs: Int32Array,
        cdf_lengths: Int32Array,
        offsets: Int32Array,
    ) -> None: ...
    @property
    def distributions(self) -> int: ...

class IndexedRansCoder:
    def __init__(self, table: CdfTable) -> None: ...
    def encode(self, symbols: Int32Array, indexes: Int32Array) -> bytes: ...
    def decode(self, payload: BytesInput, indexes: Int32Array) -> Int32Array: ...

class BufferedEncoder:
    def __init__(self, table: CdfTable) -> None: ...
    def append(self, symbols: Int32Array, indexes: Int32Array) -> None: ...
    def finish(self) -> bytes: ...

class StreamDecoder:
    def __init__(self, table: CdfTable, payload: BytesInput) -> None: ...
    def read(self, indexes: Int32Array) -> Int32Array: ...
    def finish(self) -> None: ...
    @property
    def bytes_consumed(self) -> int: ...
    @property
    def symbols_decoded(self) -> int: ...

class RansEncoder:
    def encode_with_indexes(
        self,
        symbols: IntInput,
        indexes: IntInput,
        cdfs: Sequence[Sequence[int]] | Int32Array,
        cdf_lengths: IntInput,
        offsets: IntInput,
    ) -> bytes: ...

class BufferedRansEncoder:
    def encode_with_indexes(
        self,
        symbols: IntInput,
        indexes: IntInput,
        cdfs: Sequence[Sequence[int]] | Int32Array,
        cdf_lengths: IntInput,
        offsets: IntInput,
    ) -> None: ...
    def flush(self) -> bytes: ...

class RansDecoder:
    def decode_with_indexes(
        self,
        payload: BytesInput,
        indexes: IntInput,
        cdfs: Sequence[Sequence[int]] | Int32Array,
        cdf_lengths: IntInput,
        offsets: IntInput,
    ) -> list[int]: ...
    def set_stream(self, payload: BytesInput) -> None: ...
    def decode_stream(
        self,
        indexes: IntInput,
        cdfs: Sequence[Sequence[int]] | Int32Array,
        cdf_lengths: IntInput,
        offsets: IntInput,
    ) -> list[int]: ...
