from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .backend import load_backend
from .research import (
    VerificationError,
    benchmark_trace,
    compare_results,
    inspect_trace,
    verify_trace,
)
from .trace import TraceError, load_trace

MAX_RESULT_BYTES = 256 * 1024 * 1024


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, indent=2, sort_keys=True)


def _duplicate_key(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"invalid JSON number {value}")


def _read_json(path: Path) -> Any:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    before_path: os.stat_result | None = None
    try:
        if not nofollow:
            before_path = os.lstat(path)
            if stat.S_ISLNK(before_path.st_mode):
                raise ValueError(f"{path} must not be a symbolic link")
        descriptor = os.open(path, flags | nofollow)
    except OSError as error:
        raise ValueError(f"cannot open result file {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{path} must be a regular file")
        if before.st_size < 0 or before.st_size > MAX_RESULT_BYTES:
            raise ValueError(f"{path} exceeds the result size limit")
        if before_path is not None and (
            before_path.st_dev,
            before_path.st_ino,
            before_path.st_mode,
            before_path.st_size,
            before_path.st_mtime_ns,
            before_path.st_ctime_ns,
        ) != (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ):
            raise ValueError(f"{path} changed while opening")
        chunks: list[bytes] = []
        remaining = before.st_size
        while remaining:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError(f"{path} changed while reading")
            chunks.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(descriptor)
        if (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError(f"{path} changed while reading")
        payload = b"".join(chunks)
        text = payload.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_duplicate_key,
            parse_constant=_invalid_constant,
        )
    except (RecursionError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} is not valid JSON") from error
    finally:
        os.close(descriptor)


def _safe(value: Any) -> str:
    return json.dumps(str(value), ensure_ascii=True)[1:-1]


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _positive_int(value: str) -> int:
    parsed = _nonnegative_int(value)
    if parsed == 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_finite(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return parsed


def _parse_json_value(value: str) -> Any:
    try:
        parsed = json.loads(
            value,
            object_pairs_hook=_duplicate_key,
            parse_constant=_invalid_constant,
        )
    except json.JSONDecodeError:
        return value
    pending = [parsed]
    while pending:
        item = pending.pop()
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("backend arguments must contain finite numbers")
        if isinstance(item, Mapping):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return parsed


def _backend_requests(
    specifications: Sequence[str] | None,
    arguments: Sequence[str] | None,
) -> dict[str, Any]:
    specs = list(specifications or ["ranskit=ranskit"])
    parsed_specs: dict[str, str] = {}
    for item in specs:
        if "=" not in item:
            raise ValueError("--backend must use ALIAS=SPEC")
        alias, spec = item.split("=", 1)
        if not alias or not spec or alias in parsed_specs:
            raise ValueError("backend aliases must be unique and nonempty")
        parsed_specs[alias] = spec
    options: dict[str, dict[str, Any]] = {alias: {} for alias in parsed_specs}
    for item in arguments or []:
        if ":" not in item or "=" not in item:
            raise ValueError("--backend-arg must use ALIAS:KEY=VALUE")
        alias_key, value = item.split("=", 1)
        alias, key = alias_key.split(":", 1)
        if alias not in options or not key:
            raise ValueError(f"unknown backend alias in argument: {alias}")
        options[alias][key] = _parse_json_value(value)
    return {
        alias: load_backend(spec, options[alias])
        for alias, spec in parsed_specs.items()
    }


def _print_inspect(report: Mapping[str, Any]) -> None:
    totals = report["totals"]
    print(
        f"{report['trace']['content_sha256']}  "
        f"samples={totals['samples']} streams={totals['streams']} "
        f"tables={totals['tables']} symbols={totals['symbols']} "
        f"reference_bytes={totals['reference_bytes']}"
    )
    for role, values in sorted(report["roles"].items()):
        print(
            f"role {_safe(role)}: streams={values['streams']} "
            f"symbols={values['symbols']} "
            f"reference_bytes={values['reference_bytes']}"
        )
    for table_id, values in report["tables"].items():
        label = values["label"] or "-"
        print(
            f"table {_safe(table_id[:19])} label={_safe(label)} "
            f"rows={values['rows']} "
            f"used={values['used_rows']} symbols={values['symbols']} "
            f"mean_run={values['mean_same_index_run']:.2f}"
        )


def _print_verify(report: Mapping[str, Any]) -> None:
    print(f"verify PASS  trace={report['trace']['content_sha256']}")
    for alias, values in report["backends"].items():
        print(
            f"{_safe(alias)}: streams={values['streams']} "
            f"symbols={values['symbols']} "
            f"bytes={values['bytes']} references={values['reference_matches']}"
        )


def _print_benchmark(report: Mapping[str, Any]) -> None:
    print(f"benchmark  trace={report['trace']['content_sha256']}")
    for alias, operations in report["summaries"].items():
        for operation, values in operations.items():
            print(
                f"{_safe(alias)} {_safe(operation)}: "
                f"median={values['median_ns'] / 1e6:.6f} ms "
                f"p90={values['p90_ns'] / 1e6:.6f} ms "
                f"CoV={values['cov'] * 100:.2f}% "
                f"Msym/s={values['msym_s']:.3f}"
            )


def _print_compare(report: Mapping[str, Any]) -> None:
    print(
        f"compare {_safe(report['left_backend'])} -> "
        f"{_safe(report['right_backend'])}  "
        f"trace={report['trace']['content_sha256']}"
    )
    for operation, values in report["operations"].items():
        print(
            f"{_safe(operation)}: speedup={values['speedup']:.4f}x "
            f"byte_ratio={values['byte_ratio']:.6f} "
            f"CoV={values['left_cov'] * 100:.2f}%/{values['right_cov'] * 100:.2f}%"
        )


def _fixture_root() -> Path:
    candidates = [
        Path(__file__).resolve().parent / "fixtures",
        Path(__file__).resolve().parents[2] / "fixtures",
        Path.cwd() / "fixtures",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise TraceError("fixtures directory not found")


def _run_check(args: argparse.Namespace) -> int:
    backends = {"ranskit": load_backend("ranskit")}
    if args.oracle:
        backends["compressai"] = load_backend("compressai")
    fixtures = [Path(value) for value in args.fixture]
    if not fixtures:
        root = _fixture_root()
        fixtures = sorted(root.glob("*.eect"))
    if not fixtures:
        raise TraceError("no fixtures found")
    streams = 0
    symbols = 0
    for path in fixtures:
        trace = load_trace(path)
        result = verify_trace(trace, backends)
        streams += sum(value["streams"] for value in result["backends"].values())
        symbols += sum(value["symbols"] for value in result["backends"].values())
        print(f"PASS {_safe(path.name)} {trace.content_sha256}")
    print(
        f"check PASS  fixtures={len(fixtures)} backends={len(backends)} "
        f"verified_streams={streams} verified_symbols={symbols}"
    )
    return 0


def _run_inspect(args: argparse.Namespace) -> int:
    report = inspect_trace(load_trace(args.trace))
    print(_json(report)) if args.json else _print_inspect(report)
    return 0


def _run_verify(args: argparse.Namespace) -> int:
    backends = _backend_requests(args.backend, args.backend_arg)
    report = verify_trace(load_trace(args.trace), backends)
    print(_json(report)) if args.json else _print_verify(report)
    return 0


def _run_benchmark(args: argparse.Namespace) -> int:
    backends = _backend_requests(args.backend, args.backend_arg)
    operations = tuple(value for value in args.operations.split(",") if value)
    report = benchmark_trace(
        load_trace(args.trace),
        backends,
        operations=operations,
        warmup=args.warmup,
        samples=args.samples,
        schedule=args.schedule,
        command=sys.argv,
        require_cov=args.require_cov,
    )
    gate = report["noise_gate"]
    if not gate["passed"]:
        for failure in gate["failures"]:
            print(
                f"noise gate FAIL {_safe(failure['backend'])}/"
                f"{_safe(failure['operation'])} "
                f"CoV={failure['cov']:.6f} > {gate['threshold']:.6f}",
                file=sys.stderr,
            )
        return 3
    output = Path(args.out)
    payload = (_json(report) + "\n").encode("utf-8")
    if len(payload) > MAX_RESULT_BYTES:
        raise ValueError("benchmark result exceeds the result size limit")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    _print_benchmark(report)
    print(f"wrote {_safe(output)}")
    return 0


def _run_compare(args: argparse.Namespace) -> int:
    left = _read_json(Path(args.left))
    right = _read_json(Path(args.right))
    report = compare_results(
        left,
        right,
        backend_left=args.backend_left,
        backend_right=args.backend_right,
    )
    print(_json(report)) if args.json else _print_compare(report)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ranskit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check")
    check.add_argument("--fixture", action="append", default=[])
    check.add_argument("--oracle", choices=("compressai",))
    check.set_defaults(run=_run_check)

    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("trace")
    inspect.add_argument("--json", action="store_true")
    inspect.set_defaults(run=_run_inspect)

    verify = subparsers.add_parser("verify")
    verify.add_argument("trace")
    verify.add_argument("--backend", action="append")
    verify.add_argument("--backend-arg", action="append", default=[])
    verify.add_argument("--json", action="store_true")
    verify.set_defaults(run=_run_verify)

    benchmark = subparsers.add_parser("benchmark")
    benchmark.add_argument("trace")
    benchmark.add_argument("--backend", action="append")
    benchmark.add_argument("--backend-arg", action="append", default=[])
    benchmark.add_argument("--operations", default="encode,decode")
    benchmark.add_argument("--warmup", type=_nonnegative_int, default=20)
    benchmark.add_argument("--samples", type=_positive_int, default=200)
    benchmark.add_argument("--schedule", default="alternating")
    benchmark.add_argument("--require-cov", type=_nonnegative_finite)
    benchmark.add_argument("--out", required=True)
    benchmark.set_defaults(run=_run_benchmark)

    compare = subparsers.add_parser("compare")
    compare.add_argument("left")
    compare.add_argument("right")
    compare.add_argument("--backend-left")
    compare.add_argument("--backend-right")
    compare.add_argument("--json", action="store_true")
    compare.set_defaults(run=_run_compare)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        return int(args.run(args))
    except (
        TraceError,
        VerificationError,
        OverflowError,
        TypeError,
        ValueError,
        ImportError,
        OSError,
        RecursionError,
    ) as error:
        print(f"error: {_safe(error)}", file=sys.stderr)
        return 2
