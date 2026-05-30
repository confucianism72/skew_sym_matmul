"""Test helpers for skew matmul."""

from __future__ import annotations

import torch

from skew_matmul.layout import pack_skew_dense


def make_random_symmetric_dense(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Create a random symmetric matrix."""
    a = torch.randn((n, n), device=device, dtype=torch.float32)
    sym = a + a.transpose(-1, -2)
    sym.fill_diagonal_(0)
    return sym.to(dtype)


def make_random_symmetric_packed(
    n: int,
    block_size: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    from skew_matmul.layout import pack_symmetric_dense

    if generator is None:
        dense = make_random_symmetric_dense(n, dtype, device)
    else:
        a = torch.randn((n, n), device=device, dtype=torch.float32, generator=generator)
        sym = a + a.transpose(-1, -2)
        sym.fill_diagonal_(0)
        dense = sym.to(dtype)
    return pack_symmetric_dense(dense, block_size, out_dtype=dtype)


def make_random_skew_dense(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Create a random skew-symmetric matrix with zero diagonal."""
    a = torch.randn((n, n), device=device, dtype=torch.float32)
    skew = a - a.transpose(-1, -2)
    skew.fill_diagonal_(0)
    return skew.to(dtype)


def make_random_skew_packed(
    n: int,
    block_size: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if generator is None:
        dense = make_random_skew_dense(n, dtype, device)
    else:
        a = torch.randn((n, n), device=device, dtype=torch.float32, generator=generator)
        skew = a - a.transpose(-1, -2)
        skew.fill_diagonal_(0)
        dense = skew.to(dtype)
    return pack_skew_dense(dense, block_size, out_dtype=dtype)


def tolerance_for(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 1e-2, 1e-2
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    raise ValueError(f"unsupported dtype {dtype}")
