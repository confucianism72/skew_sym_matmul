"""Canonical block-compressed storage for skew-symmetric matrices."""

from __future__ import annotations

import math
from functools import lru_cache

import torch


def _validate_power_of_two(value: int, name: str) -> None:
    if value <= 0 or (value & (value - 1)) != 0:
        raise ValueError(f"{name} must be a positive power of two, got {value}")


def num_block_rows(n: int, block_size: int) -> int:
    _validate_power_of_two(n, "n")
    _validate_power_of_two(block_size, "block_size")
    if n % block_size != 0:
        raise ValueError(f"n ({n}) must be divisible by block_size ({block_size})")
    return n // block_size


def num_skew_blocks(n: int, block_size: int) -> int:
    """Number of stored upper-triangular blocks (including diagonal)."""
    nb = num_block_rows(n, block_size)
    return nb * (nb + 1) // 2


def skew_block_offset(bi: int, bj: int, nb: int) -> int:
    """Row-major upper-triangular block index for ``bi <= bj``."""
    if bi < 0 or bj < 0 or bi >= nb or bj >= nb or bi > bj:
        raise ValueError(f"invalid block indices ({bi}, {bj}) for nb={nb}")
    return bi * nb - bi * (bi - 1) // 2 + (bj - bi)


def pack_skew_dense(
    matrix: torch.Tensor,
    block_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Pack a dense ``N x N`` skew-symmetric matrix into compressed block storage."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    n = matrix.shape[0]
    nb = num_block_rows(n, block_size)
    dtype = out_dtype or matrix.dtype
    packed = torch.zeros((num_skew_blocks(n, block_size), block_size, block_size), dtype=dtype, device=matrix.device)

    for bi in range(nb):
        rs, re = bi * block_size, (bi + 1) * block_size
        for bj in range(bi, nb):
            cs, ce = bj * block_size, (bj + 1) * block_size
            block = matrix[rs:re, cs:ce].to(dtype)
            idx = skew_block_offset(bi, bj, nb)
            packed[idx] = block
    return packed


def unpack_skew_dense(
    packed: torch.Tensor,
    n: int,
    block_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reconstruct a dense ``N x N`` skew-symmetric matrix from compressed storage."""
    nb = num_block_rows(n, block_size)
    expected = num_skew_blocks(n, block_size)
    if packed.shape != (expected, block_size, block_size):
        raise ValueError(f"expected packed shape {(expected, block_size, block_size)}, got {tuple(packed.shape)}")
    dtype = out_dtype or packed.dtype
    dense = torch.zeros((n, n), dtype=dtype, device=packed.device)

    for bi in range(nb):
        rs, re = bi * block_size, (bi + 1) * block_size
        for bj in range(bi, nb):
            cs, ce = bj * block_size, (bj + 1) * block_size
            stored = packed[skew_block_offset(bi, bj, nb)].to(dtype)
            if bi == bj:
                dense[rs:re, cs:ce] = stored
            else:
                dense[rs:re, cs:ce] = stored
                dense[cs:ce, rs:re] = -stored.transpose(-1, -2)
    return dense


def pack_symmetric_dense(
    matrix: torch.Tensor,
    block_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Pack a dense ``N x N`` symmetric matrix into canonical block storage."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    n = matrix.shape[0]
    nb = num_block_rows(n, block_size)
    dtype = out_dtype or matrix.dtype
    packed = torch.zeros((num_skew_blocks(n, block_size), block_size, block_size), dtype=dtype, device=matrix.device)

    for bi in range(nb):
        rs, re = bi * block_size, (bi + 1) * block_size
        for bj in range(bi, nb):
            cs, ce = bj * block_size, (bj + 1) * block_size
            block = matrix[rs:re, cs:ce].to(dtype)
            idx = skew_block_offset(bi, bj, nb)
            packed[idx] = block
    return packed


def unpack_symmetric_dense(
    packed: torch.Tensor,
    n: int,
    block_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reconstruct a dense ``N x N`` symmetric matrix from canonical block storage."""
    nb = num_block_rows(n, block_size)
    expected = num_skew_blocks(n, block_size)
    if packed.shape != (expected, block_size, block_size):
        raise ValueError(f"expected packed shape {(expected, block_size, block_size)}, got {tuple(packed.shape)}")
    dtype = out_dtype or packed.dtype
    dense = torch.zeros((n, n), dtype=dtype, device=packed.device)

    for bi in range(nb):
        rs, re = bi * block_size, (bi + 1) * block_size
        for bj in range(bi, nb):
            cs, ce = bj * block_size, (bj + 1) * block_size
            stored = packed[skew_block_offset(bi, bj, nb)].to(dtype)
            dense[rs:re, cs:ce] = stored
            if bi != bj:
                dense[cs:ce, rs:re] = stored.transpose(-1, -2)
    return dense


@lru_cache(maxsize=None)
def canonical_block_coords(nb: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Upper-triangular block coordinates ``(bi, bj)`` with ``bi <= bj``."""
    if nb < 0:
        raise ValueError(f"nb must be non-negative, got {nb}")
    bis: list[int] = []
    bjs: list[int] = []
    for bi in range(nb):
        for bj in range(bi, nb):
            bis.append(bi)
            bjs.append(bj)
    return tuple(bis), tuple(bjs)


def canonical_block_coords_tensors(nb: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Device tensors of canonical block coordinates for Triton kernels."""
    bis, bjs = canonical_block_coords(nb)
    return (
        torch.tensor(bis, device=device, dtype=torch.int32),
        torch.tensor(bjs, device=device, dtype=torch.int32),
    )


def resolve_block_size(block_size: int | None, n: int, default: int = 32) -> int:
    if block_size is None:
        block_size = default
    _validate_power_of_two(block_size, "block_size")
    if n % block_size != 0:
        raise ValueError(f"n ({n}) must be divisible by block_size ({block_size})")
    return block_size


def tile_size_for_block(block_size: int) -> int:
    """Pick a Triton tile size that divides the block size."""
    for candidate in (64, 32, 16, 8):
        if candidate <= block_size and block_size % candidate == 0:
            return candidate
    return min(block_size, 32)


def flops_skew_dense(n: int, k: int) -> float:
    return 2.0 * n * n * k


def flops_dense_skew(m: int, n: int) -> float:
    return 2.0 * m * n * n


def flops_skew_skew(n: int) -> float:
    return 2.0 * n * n * n


def flops_dense_pair_skew(n: int, k: int) -> float:
    return 2.0 * n * n * k


def bytes_skew_packed(n: int, block_size: int, dtype: torch.dtype) -> int:
    return num_skew_blocks(n, block_size) * block_size * block_size * dtype.itemsize


def bytes_symmetric_packed(n: int, block_size: int, dtype: torch.dtype) -> int:
    return bytes_skew_packed(n, block_size, dtype)


def bytes_dense(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    return math.prod(shape) * dtype.itemsize
