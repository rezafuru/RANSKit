from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._core import (
        BufferedEncoder as BufferedEncoder,
    )
    from ._core import (
        BufferedRansEncoder as BufferedRansEncoder,
    )
    from ._core import (
        CdfTable as CdfTable,
    )
    from ._core import (
        ConcurrentUseError as ConcurrentUseError,
    )
    from ._core import (
        IndexedRansCoder as IndexedRansCoder,
    )
    from ._core import (
        InvalidBitstreamError as InvalidBitstreamError,
    )
    from ._core import (
        InvalidInputError as InvalidInputError,
    )
    from ._core import (
        InvalidTableError as InvalidTableError,
    )
    from ._core import (
        RansDecoder as RansDecoder,
    )
    from ._core import (
        RansEncoder as RansEncoder,
    )
    from ._core import (
        StateError as StateError,
    )
    from ._core import (
        StreamDecoder as StreamDecoder,
    )
    from .backend import (
        CompressAiBackend as CompressAiBackend,
    )
    from .backend import (
        RansKitBackend as RansKitBackend,
    )
    from .backend import (
        load_backend as load_backend,
    )
    from .research import (
        VerificationError as VerificationError,
    )
    from .research import (
        benchmark_trace as benchmark_trace,
    )
    from .research import (
        compare_results as compare_results,
    )
    from .research import (
        inspect_trace as inspect_trace,
    )
    from .research import (
        verify_trace as verify_trace,
    )
    from .trace import (
        Sample as Sample,
    )
    from .trace import (
        Stream as Stream,
    )
    from .trace import (
        Table as Table,
    )
    from .trace import (
        Trace as Trace,
    )
    from .trace import (
        TraceError as TraceError,
    )
    from .trace import (
        TraceWriter as TraceWriter,
    )
    from .trace import (
        iter_streams as iter_streams,
    )
    from .trace import (
        load_trace as load_trace,
    )

__version__ = "1.0.0"

_EXPORTS = {
    "CdfTable": ("._core", "CdfTable"),
    "IndexedRansCoder": ("._core", "IndexedRansCoder"),
    "BufferedEncoder": ("._core", "BufferedEncoder"),
    "StreamDecoder": ("._core", "StreamDecoder"),
    "RansEncoder": ("._core", "RansEncoder"),
    "BufferedRansEncoder": ("._core", "BufferedRansEncoder"),
    "RansDecoder": ("._core", "RansDecoder"),
    "InvalidTableError": ("._core", "InvalidTableError"),
    "InvalidInputError": ("._core", "InvalidInputError"),
    "InvalidBitstreamError": ("._core", "InvalidBitstreamError"),
    "StateError": ("._core", "StateError"),
    "ConcurrentUseError": ("._core", "ConcurrentUseError"),
    "TraceError": (".trace", "TraceError"),
    "Table": (".trace", "Table"),
    "Stream": (".trace", "Stream"),
    "Sample": (".trace", "Sample"),
    "Trace": (".trace", "Trace"),
    "TraceWriter": (".trace", "TraceWriter"),
    "load_trace": (".trace", "load_trace"),
    "iter_streams": (".trace", "iter_streams"),
    "VerificationError": (".research", "VerificationError"),
    "inspect_trace": (".research", "inspect_trace"),
    "verify_trace": (".research", "verify_trace"),
    "benchmark_trace": (".research", "benchmark_trace"),
    "compare_results": (".research", "compare_results"),
    "RansKitBackend": (".backend", "RansKitBackend"),
    "CompressAiBackend": (".backend", "CompressAiBackend"),
    "load_backend": (".backend", "load_backend"),
}

__all__ = (
    "BufferedEncoder",
    "BufferedRansEncoder",
    "CdfTable",
    "CompressAiBackend",
    "ConcurrentUseError",
    "IndexedRansCoder",
    "InvalidBitstreamError",
    "InvalidInputError",
    "InvalidTableError",
    "RansDecoder",
    "RansEncoder",
    "RansKitBackend",
    "Sample",
    "StateError",
    "Stream",
    "StreamDecoder",
    "Table",
    "Trace",
    "TraceError",
    "TraceWriter",
    "VerificationError",
    "benchmark_trace",
    "compare_results",
    "inspect_trace",
    "iter_streams",
    "load_backend",
    "load_trace",
    "verify_trace",
)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from error
    value = getattr(importlib.import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *_EXPORTS))
