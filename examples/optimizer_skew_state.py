#!/usr/bin/env python3
"""Paper-oriented example: keep optimizer skew state in packed storage.

This script contrasts a dense ``N x N`` skew update with the packed Triton path
used by ``dense_pair_skew``. It is intended for optimizer implementations that
maintain a skew-symmetric state matrix without materializing the full dense form.

Run::

    python examples/optimizer_skew_state.py
"""

from __future__ import annotations

import torch

from skew_matmul import dense_pair_skew, num_skew_blocks, pack_skew_dense
from skew_matmul.layout import bytes_dense, bytes_skew_packed


def _peak_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024**2


def dense_optimizer_step(
    a: torch.Tensor,
    b: torch.Tensor,
    state_dense: torch.Tensor,
    *,
    alpha: float,
    beta: float,
) -> torch.Tensor:
    """Naive path: materialize ``alpha * (A @ B.T - B @ A.T) + beta * state``."""
    product = a @ b.transpose(-1, -2)
    update = alpha * (product - product.transpose(-1, -2))
    return update + beta * state_dense


def packed_optimizer_step(
    a: torch.Tensor,
    b: torch.Tensor,
    state_packed: torch.Tensor,
    *,
    alpha: float,
    beta: float,
    block_size: int,
) -> torch.Tensor:
    """Packed path: fuse the same update directly into canonical skew storage."""
    return dense_pair_skew(
        a,
        b,
        state_packed,
        alpha=alpha,
        beta=beta,
        block_size=block_size,
        out=state_packed,
        out_dtype=state_packed.dtype,
        use_triton=True,
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this example")

    torch.manual_seed(0)
    n, k, block_size = 4096, 512, 32
    dtype = torch.float16
    alpha, beta = 1.0, 0.99
    device = torch.device("cuda")

    a = torch.randn(n, k, device=device, dtype=dtype)
    b = torch.randn(n, k, device=device, dtype=dtype)

    dense_bytes = bytes_dense((n, n), dtype)
    packed_bytes = bytes_skew_packed(n, block_size, dtype)
    print(f"Problem size: N={n}, K={k}, block_size={block_size}, dtype={dtype}")
    print(f"Dense skew state:  {dense_bytes / 1024**2:8.2f} MiB")
    print(f"Packed skew state: {packed_bytes / 1024**2:8.2f} MiB")
    print(f"Storage ratio:     {dense_bytes / packed_bytes:.2f}x smaller when packed")
    print()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    state_dense = torch.zeros(n, n, device=device, dtype=dtype)
    product = a @ b.transpose(-1, -2)
    update = alpha * (product - product.transpose(-1, -2))
    state_dense.copy_(update + beta * state_dense)
    dense_peak = _peak_mib()

    del product, update, state_dense
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    state_packed = torch.zeros(
        num_skew_blocks(n, block_size),
        block_size,
        block_size,
        device=device,
        dtype=dtype,
    )
    dense_pair_skew(
        a,
        b,
        state_packed,
        alpha=alpha,
        beta=beta,
        block_size=block_size,
        out=state_packed,
        out_dtype=dtype,
        use_triton=True,
    )
    packed_peak = _peak_mib()

    print("Peak CUDA memory during one update step:")
    print(f"  dense path:  {dense_peak:8.2f} MiB")
    print(f"  packed path: {packed_peak:8.2f} MiB")
    print()
    print("Integration pattern for optimizer code:")
    print("  1. Allocate state once as packed skew: shape (num_skew_blocks(N, B), B, B)")
    print("  2. Each step call dense_pair_skew(..., C=state, out=state)")
    print("  3. Use skew_dense / dense_skew / skew_skew for downstream packed matmuls")
    print("  4. Call unpack_skew_dense only for debugging or I/O, not in the hot path")


if __name__ == "__main__":
    main()
