"""PyTorch dense baselines for correctness and benchmarking."""

from __future__ import annotations

import torch

from skew_matmul.layout import unpack_skew_dense


def _accumulate_fp32(result: torch.Tensor, out_dtype: torch.dtype | None) -> torch.Tensor:
    if out_dtype is None:
        return result
    return result.to(out_dtype)


def skew_dense_gemm_baseline(
    skew_dense: torch.Tensor,
    dense: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Matmul-only baseline using a pre-unpacked dense skew matrix."""
    x = dense.to(torch.float32)
    return _accumulate_fp32(skew_dense @ x, out_dtype or dense.dtype)


def dense_skew_gemm_baseline(
    dense: torch.Tensor,
    skew_dense: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Matmul-only baseline using a pre-unpacked dense skew matrix."""
    x = dense.to(torch.float32)
    return _accumulate_fp32(x @ skew_dense, out_dtype or dense.dtype)


def skew_skew_gemm_baseline(
    lhs_dense: torch.Tensor,
    rhs_dense: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Matmul-only baseline using pre-unpacked dense skew matrices."""
    return _accumulate_fp32(lhs_dense @ rhs_dense, out_dtype or lhs_dense.dtype)


def skew_dense_baseline(
    skew_packed: torch.Tensor,
    dense: torch.Tensor,
    n: int,
    block_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    skew = unpack_skew_dense(skew_packed, n, block_size, out_dtype=torch.float32)
    x = dense.to(torch.float32)
    return _accumulate_fp32(skew @ x, out_dtype or dense.dtype)


def dense_skew_baseline(
    dense: torch.Tensor,
    skew_packed: torch.Tensor,
    n: int,
    block_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    skew = unpack_skew_dense(skew_packed, n, block_size, out_dtype=torch.float32)
    x = dense.to(torch.float32)
    return _accumulate_fp32(x @ skew, out_dtype or dense.dtype)


def skew_skew_baseline(
    lhs_packed: torch.Tensor,
    rhs_packed: torch.Tensor,
    n: int,
    block_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    lhs = unpack_skew_dense(lhs_packed, n, block_size, out_dtype=torch.float32)
    rhs = unpack_skew_dense(rhs_packed, n, block_size, out_dtype=torch.float32)
    return _accumulate_fp32(lhs @ rhs, out_dtype or lhs_packed.dtype)
