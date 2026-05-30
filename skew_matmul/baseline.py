"""PyTorch dense baselines for correctness and benchmarking."""

from __future__ import annotations

import torch

from skew_matmul.layout import pack_skew_dense, pack_symmetric_dense, unpack_skew_dense, unpack_symmetric_dense


def _accumulate_fp32(result: torch.Tensor, out_dtype: torch.dtype | None) -> torch.Tensor:
    if out_dtype is None:
        return result
    return result.to(out_dtype)


def _as_logical_dense(matrix: torch.Tensor, transposed: bool) -> torch.Tensor:
    if transposed:
        return matrix.transpose(-1, -2)
    return matrix


def _dense_pair_f(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    a_transpose: bool,
    b_transpose: bool,
) -> torch.Tensor:
    a_logical = _as_logical_dense(a, a_transpose).to(torch.float32)
    b_logical = _as_logical_dense(b, b_transpose).to(torch.float32)
    product = a_logical @ b_logical.transpose(-1, -2)
    return product - product.transpose(-1, -2)


def dense_pair_only_baseline(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    a_transpose: bool = False,
    b_transpose: bool = False,
) -> torch.Tensor:
    """Compute dense ``A @ B.T - B @ A.T`` without packing."""
    return _dense_pair_f(a, b, a_transpose=a_transpose, b_transpose=b_transpose)


def dense_pair_skew_baseline(
    a: torch.Tensor,
    b: torch.Tensor,
    n: int,
    block_size: int,
    c_packed: torch.Tensor | None = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    a_transpose: bool = False,
    b_transpose: bool = False,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Pack ``alpha * (A @ B.T - B @ A.T) + beta * C`` into canonical skew storage."""
    result = alpha * _dense_pair_f(a, b, a_transpose=a_transpose, b_transpose=b_transpose)
    if c_packed is not None:
        c_dense = unpack_skew_dense(c_packed, n, block_size, out_dtype=torch.float32)
        result = result + beta * c_dense
    target = out_dtype or a.dtype
    return pack_skew_dense(result, block_size, out_dtype=target)


def dense_pair_skew_sym_baseline(
    a: torch.Tensor,
    b: torch.Tensor,
    n: int,
    block_size: int,
    d_packed: torch.Tensor,
    c_packed: torch.Tensor | None = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    alpha2: float = 1.0,
    beta2: float = 0.0,
    a_transpose: bool = False,
    b_transpose: bool = False,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return packed skew and symmetric outputs for ``dense_pair_skew`` with ``D``."""
    y_raw = _dense_pair_f(a, b, a_transpose=a_transpose, b_transpose=b_transpose)
    skew_dense = alpha * y_raw
    if c_packed is not None:
        skew_dense = skew_dense + beta * unpack_skew_dense(c_packed, n, block_size, out_dtype=torch.float32)
    sym_dense = alpha2 * (y_raw * y_raw) + beta2 * unpack_symmetric_dense(d_packed, n, block_size, out_dtype=torch.float32)
    target = out_dtype or a.dtype
    return (
        pack_skew_dense(skew_dense, block_size, out_dtype=target),
        pack_symmetric_dense(sym_dense, block_size, out_dtype=target),
    )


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
