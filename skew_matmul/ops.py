"""Public forward-only operators."""

from __future__ import annotations

import torch

from skew_matmul.baseline import dense_skew_baseline, skew_dense_baseline, skew_skew_baseline
from skew_matmul.kernels import dense_skew_triton, skew_dense_triton, skew_skew_triton
from skew_matmul.layout import resolve_block_size


def _resolve_out_dtype(*tensors: torch.Tensor, out_dtype: torch.dtype | None) -> torch.dtype:
    if out_dtype is not None:
        return out_dtype
    return tensors[0].dtype


def skew_dense(
    skew_packed: torch.Tensor,
    dense: torch.Tensor,
    *,
    block_size: int | None = None,
    out_dtype: torch.dtype | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute ``A_skew @ X_dense`` with compressed skew storage."""
    n = dense.shape[0]
    b = resolve_block_size(block_size, n)
    target = _resolve_out_dtype(skew_packed, dense, out_dtype=out_dtype)
    if use_triton and dense.is_cuda:
        return skew_dense_triton(skew_packed, dense, n, b, out_dtype=target)
    return skew_dense_baseline(skew_packed, dense, n, b, out_dtype=target)


def dense_skew(
    dense: torch.Tensor,
    skew_packed: torch.Tensor,
    *,
    block_size: int | None = None,
    out_dtype: torch.dtype | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute ``X_dense @ A_skew`` with compressed skew storage."""
    n = dense.shape[1]
    b = resolve_block_size(block_size, n)
    target = _resolve_out_dtype(dense, skew_packed, out_dtype=out_dtype)
    if use_triton and dense.is_cuda:
        return dense_skew_triton(dense, skew_packed, n, b, out_dtype=target)
    return dense_skew_baseline(dense, skew_packed, n, b, out_dtype=target)


def skew_skew(
    lhs_packed: torch.Tensor,
    rhs_packed: torch.Tensor,
    *,
    n: int,
    block_size: int | None = None,
    out_dtype: torch.dtype | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute ``A_skew @ B_skew`` with compressed skew storage on both sides."""
    b = resolve_block_size(block_size, n)
    target = _resolve_out_dtype(lhs_packed, rhs_packed, out_dtype=out_dtype)
    if use_triton and lhs_packed.is_cuda:
        return skew_skew_triton(lhs_packed, rhs_packed, n, b, out_dtype=target)
    return skew_skew_baseline(lhs_packed, rhs_packed, n, b, out_dtype=target)
