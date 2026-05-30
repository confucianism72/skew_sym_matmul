"""Public forward-only operators."""

from __future__ import annotations

import torch

from skew_matmul.baseline import dense_pair_skew_baseline, dense_skew_baseline, skew_dense_baseline, skew_skew_baseline
from skew_matmul.kernels import dense_pair_skew_triton, dense_skew_triton, skew_dense_triton, skew_skew_triton
from skew_matmul.layout import num_skew_blocks, resolve_block_size


def _resolve_out_dtype(*tensors: torch.Tensor, out_dtype: torch.dtype | None) -> torch.dtype:
    if out_dtype is not None:
        return out_dtype
    return tensors[0].dtype


def _resolve_logical_nk(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    a_transpose: bool,
    b_transpose: bool,
) -> tuple[int, int]:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("A and B must be rank-2 tensors")
    if a_transpose:
        k_a, n_a = a.shape
    else:
        n_a, k_a = a.shape
    if b_transpose:
        k_b, n_b = b.shape
    else:
        n_b, k_b = b.shape
    if n_a != n_b:
        raise ValueError(f"A and B logical row counts must match, got {n_a} and {n_b}")
    if k_a != k_b:
        raise ValueError(f"A and B logical inner dimensions must match, got {k_a} and {k_b}")
    return n_a, k_a


def _validate_packed_skew(
    packed: torch.Tensor,
    *,
    name: str,
    n: int,
    block_size: int,
) -> None:
    expected = (num_skew_blocks(n, block_size), block_size, block_size)
    if tuple(packed.shape) != expected:
        raise ValueError(f"{name} must have shape {expected}, got {tuple(packed.shape)}")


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


def dense_pair_skew(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor | None = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    block_size: int | None = None,
    a_transpose: bool = False,
    b_transpose: bool = False,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute ``alpha * (A @ B.T - B @ A.T) + beta * C`` into packed skew storage."""
    n, k = _resolve_logical_nk(a, b, a_transpose=a_transpose, b_transpose=b_transpose)
    bsize = resolve_block_size(block_size, n)
    target = out_dtype or (out.dtype if out is not None else _resolve_out_dtype(a, b, out_dtype=out_dtype))

    if c is not None:
        _validate_packed_skew(c, name="C", n=n, block_size=bsize)
    if out is not None:
        _validate_packed_skew(out, name="out", n=n, block_size=bsize)
        if out.device != a.device:
            raise ValueError("out must live on the same device as A")

    if use_triton and a.is_cuda:
        return dense_pair_skew_triton(
            a,
            b,
            n,
            k,
            bsize,
            c_packed=c,
            alpha=alpha,
            beta=beta if c is not None else 0.0,
            a_transpose=a_transpose,
            b_transpose=b_transpose,
            out=out,
            out_dtype=target,
        )

    result = dense_pair_skew_baseline(
        a,
        b,
        n,
        bsize,
        c,
        alpha=alpha,
        beta=beta if c is not None else 0.0,
        a_transpose=a_transpose,
        b_transpose=b_transpose,
        out_dtype=target,
    )
    if out is not None:
        out.copy_(result)
        return out
    return result
