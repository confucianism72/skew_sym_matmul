#!/usr/bin/env python3
"""Benchmark Triton skew matmul operators against dense PyTorch baselines."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from skew_matmul.baseline import (
    dense_pair_only_baseline,
    dense_pair_skew_baseline,
    dense_pair_skew_sym_baseline,
    dense_skew_baseline,
    dense_skew_gemm_baseline,
    skew_dense_baseline,
    skew_dense_gemm_baseline,
    skew_skew_baseline,
    skew_skew_gemm_baseline,
)
from skew_matmul.layout import (
    bytes_dense,
    bytes_skew_packed,
    bytes_symmetric_packed,
    flops_dense_pair_skew,
    flops_dense_skew,
    flops_skew_dense,
    flops_skew_skew,
    unpack_skew_dense,
)
from skew_matmul.ops import dense_pair_skew, dense_skew, skew_dense, skew_skew
from tests.conftest import make_random_skew_packed, make_random_symmetric_packed


@dataclass
class BenchResult:
    op: str
    n: int
    k: int
    block_size: int
    dtype: str
    impl: str
    latency_ms: float
    peak_mem_mib: float
    tflops: float
    gbps: float


def _dtype_from_name(name: str) -> torch.dtype:
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]


def _dtype_label(dtype: torch.dtype) -> str:
    return str(dtype).split(".")[-1]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_and_peak_fn(fn, warmup: int, iters: int, device: torch.device) -> tuple[float, float]:
    torch.cuda.empty_cache()
    _sync(device)
    for _ in range(warmup):
        fn()
    _sync(device)

    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    elapsed = time.perf_counter() - start
    peak_mem_mib = torch.cuda.max_memory_allocated(device) / 1024**2
    return elapsed / iters * 1e3, peak_mem_mib


def _append_result(
    results: list[BenchResult],
    *,
    op: str,
    n: int,
    k: int,
    block_size: int,
    dtype: torch.dtype,
    impl: str,
    latency_ms: float,
    peak_mem_mib: float,
    flops: float,
    bytes_moved: int,
) -> None:
    tflops = flops / latency_ms / 1e9 if flops > 0 else 0.0
    gbps = bytes_moved / latency_ms / 1e6 if bytes_moved > 0 else 0.0
    results.append(
        BenchResult(op, n, k, block_size, _dtype_label(dtype), impl, latency_ms, peak_mem_mib, tflops, gbps)
    )


def _unpack_bytes(n: int, block_size: int, dtype: torch.dtype, *, num_skew: int = 1) -> int:
    return num_skew * (
        bytes_skew_packed(n, block_size, dtype) + bytes_dense((n, n), torch.float32)
    )


def bench_skew_dense(n: int, k: int, block_size: int, dtype: torch.dtype, warmup: int, iters: int) -> list[BenchResult]:
    device = torch.device("cuda")
    skew = make_random_skew_packed(n, block_size, dtype, device)
    dense = torch.randn((n, k), device=device, dtype=dtype)
    results: list[BenchResult] = []

    cases = (
        ("triton", lambda: skew_dense(skew, dense, block_size=block_size, out_dtype=dtype, use_triton=True)),
        ("baseline", lambda: skew_dense_baseline(skew, dense, n, block_size, out_dtype=dtype)),
        ("unpack", lambda: unpack_skew_dense(skew, n, block_size, out_dtype=torch.float32)),
    )
    matmul_bytes = bytes_dense((n, n), torch.float32) + bytes_dense((n, k), dtype) + bytes_dense((n, k), torch.float32)
    flops = flops_skew_dense(n, k)

    for impl, fn in cases:
        latency, peak_mem_mib = _time_and_peak_fn(fn, warmup, iters, device)
        if impl == "unpack":
            _append_result(
                results,
                op="skew_dense",
                n=n,
                k=k,
                block_size=block_size,
                dtype=dtype,
                impl=impl,
                latency_ms=latency,
                peak_mem_mib=peak_mem_mib,
                flops=0.0,
                bytes_moved=_unpack_bytes(n, block_size, dtype),
            )
        else:
            _append_result(
                results,
                op="skew_dense",
                n=n,
                k=k,
                block_size=block_size,
                dtype=dtype,
                impl=impl,
                latency_ms=latency,
                peak_mem_mib=peak_mem_mib,
                flops=flops,
                bytes_moved=matmul_bytes if impl == "gemm" else (
                    _unpack_bytes(n, block_size, dtype) + matmul_bytes if impl == "baseline" else
                    bytes_skew_packed(n, block_size, dtype) + matmul_bytes
                ),
            )
    skew_unpacked = unpack_skew_dense(skew, n, block_size, out_dtype=torch.float32)
    latency, peak_mem_mib = _time_and_peak_fn(
        lambda: skew_dense_gemm_baseline(skew_unpacked, dense, out_dtype=dtype),
        warmup,
        iters,
        device,
    )
    _append_result(
        results,
        op="skew_dense",
        n=n,
        k=k,
        block_size=block_size,
        dtype=dtype,
        impl="gemm",
        latency_ms=latency,
        peak_mem_mib=peak_mem_mib,
        flops=flops,
        bytes_moved=matmul_bytes,
    )
    del skew_unpacked
    return results


def bench_dense_skew(m: int, n: int, block_size: int, dtype: torch.dtype, warmup: int, iters: int) -> list[BenchResult]:
    device = torch.device("cuda")
    skew = make_random_skew_packed(n, block_size, dtype, device)
    dense = torch.randn((m, n), device=device, dtype=dtype)
    results: list[BenchResult] = []

    cases = (
        ("triton", lambda: dense_skew(dense, skew, block_size=block_size, out_dtype=dtype, use_triton=True)),
        ("baseline", lambda: dense_skew_baseline(dense, skew, n, block_size, out_dtype=dtype)),
        ("unpack", lambda: unpack_skew_dense(skew, n, block_size, out_dtype=torch.float32)),
    )
    matmul_bytes = bytes_dense((m, n), dtype) + bytes_dense((n, n), torch.float32) + bytes_dense((m, n), torch.float32)
    flops = flops_dense_skew(m, n)

    for impl, fn in cases:
        latency, peak_mem_mib = _time_and_peak_fn(fn, warmup, iters, device)
        if impl == "unpack":
            _append_result(
                results,
                op="dense_skew",
                n=n,
                k=m,
                block_size=block_size,
                dtype=dtype,
                impl=impl,
                latency_ms=latency,
                peak_mem_mib=peak_mem_mib,
                flops=0.0,
                bytes_moved=_unpack_bytes(n, block_size, dtype),
            )
        else:
            _append_result(
                results,
                op="dense_skew",
                n=n,
                k=m,
                block_size=block_size,
                dtype=dtype,
                impl=impl,
                latency_ms=latency,
                peak_mem_mib=peak_mem_mib,
                flops=flops,
                bytes_moved=matmul_bytes if impl == "gemm" else (
                    _unpack_bytes(n, block_size, dtype) + matmul_bytes if impl == "baseline" else
                    bytes_skew_packed(n, block_size, dtype) + matmul_bytes
                ),
            )
    skew_unpacked = unpack_skew_dense(skew, n, block_size, out_dtype=torch.float32)
    latency, peak_mem_mib = _time_and_peak_fn(
        lambda: dense_skew_gemm_baseline(dense, skew_unpacked, out_dtype=dtype),
        warmup,
        iters,
        device,
    )
    _append_result(
        results,
        op="dense_skew",
        n=n,
        k=m,
        block_size=block_size,
        dtype=dtype,
        impl="gemm",
        latency_ms=latency,
        peak_mem_mib=peak_mem_mib,
        flops=flops,
        bytes_moved=matmul_bytes,
    )
    del skew_unpacked
    return results


def bench_skew_skew(n: int, block_size: int, dtype: torch.dtype, warmup: int, iters: int) -> list[BenchResult]:
    device = torch.device("cuda")
    lhs = make_random_skew_packed(n, block_size, dtype, device)
    rhs = make_random_skew_packed(n, block_size, dtype, device)
    results: list[BenchResult] = []

    def unpack_both() -> None:
        unpack_skew_dense(lhs, n, block_size, out_dtype=torch.float32)
        unpack_skew_dense(rhs, n, block_size, out_dtype=torch.float32)

    cases = (
        ("triton", lambda: skew_skew(lhs, rhs, n=n, block_size=block_size, out_dtype=dtype, use_triton=True)),
        ("baseline", lambda: skew_skew_baseline(lhs, rhs, n, block_size, out_dtype=dtype)),
        ("unpack", unpack_both),
    )
    matmul_bytes = 2 * bytes_dense((n, n), torch.float32) + bytes_dense((n, n), torch.float32)
    flops = flops_skew_skew(n)

    for impl, fn in cases:
        latency, peak_mem_mib = _time_and_peak_fn(fn, warmup, iters, device)
        if impl == "unpack":
            _append_result(
                results,
                op="skew_skew",
                n=n,
                k=n,
                block_size=block_size,
                dtype=dtype,
                impl=impl,
                latency_ms=latency,
                peak_mem_mib=peak_mem_mib,
                flops=0.0,
                bytes_moved=_unpack_bytes(n, block_size, dtype, num_skew=2),
            )
        else:
            _append_result(
                results,
                op="skew_skew",
                n=n,
                k=n,
                block_size=block_size,
                dtype=dtype,
                impl=impl,
                latency_ms=latency,
                peak_mem_mib=peak_mem_mib,
                flops=flops,
                bytes_moved=matmul_bytes if impl == "gemm" else (
                    _unpack_bytes(n, block_size, dtype, num_skew=2) + matmul_bytes if impl == "baseline" else
                    2 * bytes_skew_packed(n, block_size, dtype) + matmul_bytes
                ),
            )
    lhs_dense = unpack_skew_dense(lhs, n, block_size, out_dtype=torch.float32)
    rhs_dense = unpack_skew_dense(rhs, n, block_size, out_dtype=torch.float32)
    latency, peak_mem_mib = _time_and_peak_fn(
        lambda: skew_skew_gemm_baseline(lhs_dense, rhs_dense, out_dtype=dtype),
        warmup,
        iters,
        device,
    )
    _append_result(
        results,
        op="skew_skew",
        n=n,
        k=n,
        block_size=block_size,
        dtype=dtype,
        impl="gemm",
        latency_ms=latency,
        peak_mem_mib=peak_mem_mib,
        flops=flops,
        bytes_moved=matmul_bytes,
    )
    del lhs_dense, rhs_dense
    return results


def bench_dense_pair_skew(n: int, k: int, block_size: int, dtype: torch.dtype, warmup: int, iters: int) -> list[BenchResult]:
    device = torch.device("cuda")
    a = torch.randn((n, k), device=device, dtype=dtype)
    b = torch.randn((n, k), device=device, dtype=dtype)
    c = make_random_skew_packed(n, block_size, dtype, device)
    d = make_random_symmetric_packed(n, block_size, dtype, device)
    results: list[BenchResult] = []

    cases = (
        ("triton", lambda: dense_pair_skew(a, b, c, alpha=0.75, beta=0.25, block_size=block_size, out_dtype=dtype, use_triton=True)),
        ("triton_sym", lambda: dense_pair_skew(a, b, c, d=d, alpha=0.75, beta=0.25, alpha2=0.5, beta2=0.25, block_size=block_size, out_dtype=dtype, use_triton=True)),
        ("baseline", lambda: dense_pair_skew_baseline(a, b, n, block_size, c, alpha=0.75, beta=0.25, out_dtype=dtype)),
        ("baseline_sym", lambda: dense_pair_skew_sym_baseline(a, b, n, block_size, d, c, alpha=0.75, beta=0.25, alpha2=0.5, beta2=0.25, out_dtype=dtype)),
        ("dense_only", lambda: dense_pair_only_baseline(a, b)),
    )
    dense_bytes = 2 * bytes_dense((n, k), dtype) + bytes_dense((n, n), torch.float32)
    packed_bytes = bytes_skew_packed(n, block_size, dtype)
    sym_bytes = bytes_symmetric_packed(n, block_size, dtype)
    flops = flops_dense_pair_skew(n, k)

    for impl, fn in cases:
        latency, peak_mem_mib = _time_and_peak_fn(fn, warmup, iters, device)
        if impl == "dense_only":
            bytes_moved = dense_bytes
        elif impl == "baseline":
            bytes_moved = dense_bytes + packed_bytes + bytes_dense((n, n), torch.float32)
        elif impl == "baseline_sym":
            bytes_moved = dense_bytes + packed_bytes + sym_bytes + 2 * bytes_dense((n, n), torch.float32)
        elif impl == "triton_sym":
            bytes_moved = dense_bytes + 2 * packed_bytes + sym_bytes
        else:
            bytes_moved = dense_bytes + 2 * packed_bytes
        _append_result(
            results,
            op="dense_pair_skew",
            n=n,
            k=k,
            block_size=block_size,
            dtype=dtype,
            impl=impl,
            latency_ms=latency,
            peak_mem_mib=peak_mem_mib,
            flops=flops,
            bytes_moved=bytes_moved,
        )
    return results


def print_results(results: list[BenchResult]) -> None:
    header = f"{'op':12} {'N':>6} {'K':>6} {'B':>4} {'dtype':>7} {'impl':>10} {'ms':>10} {'peak MiB':>10} {'TFLOP/s':>10} {'GB/s':>10} {'speedup':>8}"
    print(header)
    print("-" * len(header))

    grouped: dict[tuple, list[BenchResult]] = {}
    for row in results:
        key = (row.op, row.n, row.k, row.block_size, row.dtype)
        grouped.setdefault(key, []).append(row)

    for rows in grouped.values():
        full_base = next((r.latency_ms for r in rows if r.impl == "baseline"), None)
        gemm_base = next((r.latency_ms for r in rows if r.impl == "gemm"), None)
        for row in rows:
            if row.impl == "triton" and full_base:
                speedup_str = f"{full_base / row.latency_ms:.2f}x"
            elif row.impl == "triton" and gemm_base:
                speedup_str = f"{gemm_base / row.latency_ms:.2f}x"
            elif row.impl == "gemm" and full_base:
                speedup_str = f"{full_base / row.latency_ms:.2f}x"
            else:
                speedup_str = "-"
            tflops_str = f"{row.tflops:10.3f}" if row.tflops > 0 else f"{'-':>10}"
            print(
                f"{row.op:12} {row.n:6d} {row.k:6d} {row.block_size:4d} {row.dtype:>7} {row.impl:>10} "
                f"{row.latency_ms:10.4f} {row.peak_mem_mib:10.1f} {tflops_str} {row.gbps:10.3f} {speedup_str:>8}"
            )


def write_csv(path: Path, results: list[BenchResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["op", "n", "k", "block_size", "dtype", "impl", "latency_ms", "peak_mem_mib", "tflops", "gbps"])
        for row in results:
            writer.writerow([row.op, row.n, row.k, row.block_size, row.dtype, row.impl, row.latency_ms, row.peak_mem_mib, row.tflops, row.gbps])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=["skew_dense", "dense_skew", "skew_skew", "dense_pair_skew", "all"], default="all")
    parser.add_argument("--n", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--k", type=int, default=None, help="Inner/outer dense dimension; defaults to N")
    parser.add_argument("--m", type=int, default=None, help="Rows for dense_skew; defaults to N")
    parser.add_argument("--block-size", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], nargs="+", default=["fp32", "fp16", "bf16"])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for benchmarks")

    results: list[BenchResult] = []
    for n in args.n:
        k = args.k or n
        m = args.m or n
        for block_size in args.block_size:
            if n % block_size != 0:
                continue
            for dtype_name in args.dtype:
                dtype = _dtype_from_name(dtype_name)
                if args.op in ("skew_dense", "all"):
                    results.extend(bench_skew_dense(n, k, block_size, dtype, args.warmup, args.iters))
                if args.op in ("dense_skew", "all"):
                    results.extend(bench_dense_skew(m, n, block_size, dtype, args.warmup, args.iters))
                if args.op in ("skew_skew", "all"):
                    results.extend(bench_skew_skew(n, block_size, dtype, args.warmup, args.iters))
                if args.op in ("dense_pair_skew", "all"):
                    results.extend(bench_dense_pair_skew(n, k, block_size, dtype, args.warmup, args.iters))

    print_results(results)
    if args.csv:
        write_csv(args.csv, results)


if __name__ == "__main__":
    main()
