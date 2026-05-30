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

from skew_matmul.baseline import dense_skew_baseline, skew_dense_baseline, skew_skew_baseline
from skew_matmul.layout import (
    bytes_dense,
    bytes_skew_packed,
    flops_dense_skew,
    flops_skew_dense,
    flops_skew_skew,
)
from skew_matmul.ops import dense_skew, skew_dense, skew_skew
from tests.conftest import make_random_skew_packed


@dataclass
class BenchResult:
    op: str
    n: int
    k: int
    block_size: int
    dtype: str
    impl: str
    latency_ms: float
    tflops: float
    gbps: float


def _dtype_from_name(name: str) -> torch.dtype:
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_fn(fn, warmup: int, iters: int, device: torch.device) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    elapsed = time.perf_counter() - start
    return elapsed / iters * 1e3


def bench_skew_dense(n: int, k: int, block_size: int, dtype: torch.dtype, warmup: int, iters: int) -> list[BenchResult]:
    device = torch.device("cuda")
    skew = make_random_skew_packed(n, block_size, dtype, device)
    dense = torch.randn((n, k), device=device, dtype=dtype)
    results: list[BenchResult] = []

    for impl, fn in (
        ("triton", lambda: skew_dense(skew, dense, block_size=block_size, out_dtype=dtype, use_triton=True)),
        ("baseline", lambda: skew_dense_baseline(skew, dense, n, block_size, out_dtype=dtype)),
    ):
        latency = _time_fn(fn, warmup, iters, device)
        flops = flops_skew_dense(n, k)
        bytes_moved = bytes_skew_packed(n, block_size, dtype) + bytes_dense((n, k), dtype) + bytes_dense((n, k), torch.float32)
        results.append(
            BenchResult("skew_dense", n, k, block_size, str(dtype).split(".")[-1], impl, latency, flops / latency / 1e9, bytes_moved / latency / 1e6)
        )
    return results


def bench_dense_skew(m: int, n: int, block_size: int, dtype: torch.dtype, warmup: int, iters: int) -> list[BenchResult]:
    device = torch.device("cuda")
    skew = make_random_skew_packed(n, block_size, dtype, device)
    dense = torch.randn((m, n), device=device, dtype=dtype)
    results: list[BenchResult] = []

    for impl, fn in (
        ("triton", lambda: dense_skew(dense, skew, block_size=block_size, out_dtype=dtype, use_triton=True)),
        ("baseline", lambda: dense_skew_baseline(dense, skew, n, block_size, out_dtype=dtype)),
    ):
        latency = _time_fn(fn, warmup, iters, device)
        flops = flops_dense_skew(m, n)
        bytes_moved = bytes_dense((m, n), dtype) + bytes_skew_packed(n, block_size, dtype) + bytes_dense((m, n), torch.float32)
        results.append(
            BenchResult("dense_skew", n, m, block_size, str(dtype).split(".")[-1], impl, latency, flops / latency / 1e9, bytes_moved / latency / 1e6)
        )
    return results


def bench_skew_skew(n: int, block_size: int, dtype: torch.dtype, warmup: int, iters: int) -> list[BenchResult]:
    device = torch.device("cuda")
    lhs = make_random_skew_packed(n, block_size, dtype, device)
    rhs = make_random_skew_packed(n, block_size, dtype, device)
    results: list[BenchResult] = []

    for impl, fn in (
        ("triton", lambda: skew_skew(lhs, rhs, n=n, block_size=block_size, out_dtype=dtype, use_triton=True)),
        ("baseline", lambda: skew_skew_baseline(lhs, rhs, n, block_size, out_dtype=dtype)),
    ):
        latency = _time_fn(fn, warmup, iters, device)
        flops = flops_skew_skew(n)
        bytes_moved = 2 * bytes_skew_packed(n, block_size, dtype) + bytes_dense((n, n), torch.float32)
        results.append(
            BenchResult("skew_skew", n, n, block_size, str(dtype).split(".")[-1], impl, latency, flops / latency / 1e9, bytes_moved / latency / 1e6)
        )
    return results


def print_results(results: list[BenchResult]) -> None:
    header = f"{'op':12} {'N':>6} {'K':>6} {'B':>4} {'dtype':>7} {'impl':>8} {'ms':>10} {'TFLOP/s':>10} {'GB/s':>10} {'speedup':>8}"
    print(header)
    print("-" * len(header))

    grouped: dict[tuple, list[BenchResult]] = {}
    for row in results:
        key = (row.op, row.n, row.k, row.block_size, row.dtype)
        grouped.setdefault(key, []).append(row)

    for key, rows in grouped.items():
        base = next((r.latency_ms for r in rows if r.impl == "baseline"), None)
        for row in rows:
            speedup = base / row.latency_ms if base and row.impl == "triton" else (row.latency_ms / base if base and row.impl == "baseline" else 1.0)
            speedup_str = f"{speedup:.2f}x" if row.impl == "triton" and base else "-"
            print(
                f"{row.op:12} {row.n:6d} {row.k:6d} {row.block_size:4d} {row.dtype:>7} {row.impl:>8} "
                f"{row.latency_ms:10.4f} {row.tflops:10.3f} {row.gbps:10.3f} {speedup_str:>8}"
            )


def write_csv(path: Path, results: list[BenchResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["op", "n", "k", "block_size", "dtype", "impl", "latency_ms", "tflops", "gbps"])
        for row in results:
            writer.writerow([row.op, row.n, row.k, row.block_size, row.dtype, row.impl, row.latency_ms, row.tflops, row.gbps])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=["skew_dense", "dense_skew", "skew_skew", "all"], default="all")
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

    print_results(results)
    if args.csv:
        write_csv(args.csv, results)


if __name__ == "__main__":
    main()
