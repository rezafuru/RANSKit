from pathlib import Path

import numpy as np

from ranskit import CdfTable, IndexedRansCoder, TraceWriter

output = Path("example.eect")
cdfs = np.array(
    [
        [0, 20000, 50000, 65536, 0],
        [0, 1000, 10000, 30000, 65536],
    ],
    dtype=np.int32,
)
lengths = np.array([4, 5], dtype=np.int32)
offsets = np.array([-1, -2], dtype=np.int32)
symbols = np.array([-1, 0, 1, -2, 4, -2, -1, 0, 1], dtype=np.int32)
indexes = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)

table = CdfTable(cdfs, lengths, offsets)
payload = IndexedRansCoder(table).encode(symbols, indexes)

with TraceWriter(
    output,
    provenance={"producer": {"name": "capture example", "revision": "1"}},
) as trace:
    table_id = trace.add_table(cdfs, lengths, offsets, precision_bits=16)
    with trace.sample("sample-0000", denominators={"symbols": symbols.size}) as sample:
        sample.add_stream(
            table_id,
            symbols,
            indexes,
            role="conditional",
            reference=payload,
            bitstream_format="rans64-compressai-v1",
        )

print(output)
