"""Public forward-only operators."""

from __future__ import annotations

from typing import overload

import torch

from skew_matmul.baseline import (
    dense_pair_skew_baseline,
    dense_pair_skew_sym_baseline,
    dense_skew_baseline,
    skew_dense_baseline,
    skew_skew_baseline,
)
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


def _validate_packed_block(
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


@overload
def dense_pair_skew(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor | None = ...,
    *,
    d: None = ...,
    alpha: float = ...,
    beta: float = ...,
    alpha2: float = ...,
    beta2: float = ...,
    block_size: int | None = ...,
    a_transpose: bool = ...,
    b_transpose: bool = ...,
    out: torch.Tensor | None = ...,
    out_sym: None = ...,
    out_dtype: torch.dtype | None = ...,
    use_triton: bool = ...,
) -> torch.Tensor: ...


@overload
def dense_pair_skew(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor | None = ...,
    *,
    d: torch.Tensor,
    alpha: float = ...,
    beta: float = ...,
    alpha2: float = ...,
    beta2: float = ...,
    block_size: int | None = ...,
    a_transpose: bool = ...,
    b_transpose: bool = ...,
    out: torch.Tensor | None = ...,
    out_sym: torch.Tensor | None = ...,
    out_dtype: torch.dtype | None = ...,
    use_triton: bool = ...,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def dense_pair_skew(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor | None = None,
    *,
    d: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    alpha2: float = 1.0,
    beta2: float = 0.0,
    block_size: int | None = None,
    a_transpose: bool = False,
    b_transpose: bool = False,
    out: torch.Tensor | None = None,
    out_sym: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_triton: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute packed skew and optional symmetric outputs from ``A`` and ``B``.

    Skew output: ``alpha * (A @ B.T - B @ A.T) + beta * C``.
    When ``d`` is provided, also returns symmetric
    ``alpha2 * ((A @ B.T - B @ A.T) ** 2) + beta2 * D`` with elementwise square.
    """
    n, k = _resolve_logical_nk(a, b, a_transpose=a_transpose, b_transpose=b_transpose)
    bsize = resolve_block_size(block_size, n)
    target = out_dtype or (out.dtype if out is not None else _resolve_out_dtype(a, b, out_dtype=out_dtype))

    if c is not None:
        _validate_packed_block(c, name="C", n=n, block_size=bsize)
    if d is not None:
        _validate_packed_block(d, name="D", n=n, block_size=bsize)
        if d.device != a.device:
            raise ValueError("D must live on the same device as A")
    if out is not None:
        _validate_packed_block(out, name="out", n=n, block_size=bsize)
        if out.device != a.device:
            raise ValueError("out must live on the same device as A")
    if out_sym is not None:
        _validate_packed_block(out_sym, name="out_sym", n=n, block_size=bsize)
        if out_sym.device != a.device:
            raise ValueError("out_sym must live on the same device as A")

    beta_eff = beta if c is not None else 0.0
    beta2_eff = beta2 if d is not None else 0.0

    if use_triton and a.is_cuda:
        result = dense_pair_skew_triton(
            a,
            b,
            n,
            k,
            bsize,
            c_packed=c,
            d_packed=d,
            alpha=alpha,
            beta=beta_eff,
            alpha2=alpha2,
            beta2=beta2_eff,
            a_transpose=a_transpose,
            b_transpose=b_transpose,
            out=out,
            out_sym=out_sym,
            out_dtype=target,
        )
        return result

    if d is not None:
        skew, sym = dense_pair_skew_sym_baseline(
            a,
            b,
            n,
            bsize,
            d,
            c,
            alpha=alpha,
            beta=beta_eff,
            alpha2=alpha2,
            beta2=beta2_eff,
            a_transpose=a_transpose,
            b_transpose=b_transpose,
            out_dtype=target,
        )
        if out is not None:
            out.copy_(skew)
            skew = out
        if out_sym is not None:
            out_sym.copy_(sym)
            sym = out_sym
        return skew, sym

    result = dense_pair_skew_baseline(
        a,
        b,
        n,
        bsize,
        c,
        alpha=alpha,
        beta=beta_eff,
        a_transpose=a_transpose,
        b_transpose=b_transpose,
        out_dtype=target,
    )
    if out is not None:
        out.copy_(result)
        return out
    return result
