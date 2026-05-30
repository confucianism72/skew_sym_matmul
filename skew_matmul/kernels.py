"""Triton kernels for block-compressed skew-symmetric matrix multiplication."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from skew_matmul.layout import canonical_block_coords_tensors, tile_size_for_block


@triton.jit
def _skew_block_offset(bi, bj, nb):
    return bi * nb - bi * (bi - 1) // 2 + (bj - bi)


@triton.jit
def skew_dense_kernel(
    skew_ptr,
    dense_ptr,
    out_ptr,
    n,
    k,
    nb,
    stride_skew_block,
    stride_skew_row,
    stride_skew_col,
    stride_dense_row,
    stride_dense_col,
    stride_out_row,
    stride_out_col,
    BLOCK_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    bi = tl.program_id(0)
    col_tile = tl.program_id(1)

    row_base = bi * BLOCK_B
    col_base = col_tile * BLOCK_N

    offs_m = tl.arange(0, BLOCK_B)
    offs_n = col_base + tl.arange(0, BLOCK_N)
    row_abs = row_base + offs_m
    mask_m = row_abs < n
    mask_n = offs_n < k

    acc = tl.zeros((BLOCK_B, BLOCK_N), dtype=tl.float32)

    for bj in range(nb):
        for kk in tl.static_range(0, BLOCK_B, BLOCK_K):
            offs_k = kk + tl.arange(0, BLOCK_K)

            lo = min(bi, bj)
            hi = max(bi, bj)
            idx = _skew_block_offset(lo, hi, nb)
            base = skew_ptr + idx * stride_skew_block
            direct = tl.load(
                base + offs_m[:, None] * stride_skew_row + offs_k[None, :] * stride_skew_col,
            )
            trans = tl.load(
                base + offs_k[None, :] * stride_skew_row + offs_m[:, None] * stride_skew_col,
            )
            a = tl.where(bi > bj, -trans, direct)

            dense_row = bj * BLOCK_B + offs_k
            b = tl.load(
                dense_ptr + dense_row[:, None] * stride_dense_row + offs_n[None, :] * stride_dense_col,
                mask=(dense_row[:, None] < n) & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)

            acc += tl.dot(a.to(tl.float32), b, allow_tf32=False)

    tl.store(
        out_ptr + row_abs[:, None] * stride_out_row + offs_n[None, :] * stride_out_col,
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def dense_skew_kernel(
    dense_ptr,
    skew_ptr,
    out_ptr,
    m,
    n,
    nb,
    stride_dense_row,
    stride_dense_col,
    stride_skew_block,
    stride_skew_row,
    stride_skew_col,
    stride_out_row,
    stride_out_col,
    BLOCK_B: tl.constexpr,
):
    bi = tl.program_id(0)
    bk = tl.program_id(1)

    row_base = bi * BLOCK_B
    col_base = bk * BLOCK_B

    offs_m = row_base + tl.arange(0, BLOCK_B)
    offs_n = col_base + tl.arange(0, BLOCK_B)
    rel_m = tl.arange(0, BLOCK_B)
    rel_n = tl.arange(0, BLOCK_B)
    mask_m = offs_m < m
    mask_n = offs_n < n

    acc = tl.zeros((BLOCK_B, BLOCK_B), dtype=tl.float32)

    for bj in range(nb):
        offs_k = tl.arange(0, BLOCK_B)
        dense_col = bj * BLOCK_B + offs_k

        a = tl.load(
            dense_ptr + offs_m[:, None] * stride_dense_row + dense_col[None, :] * stride_dense_col,
            mask=mask_m[:, None] & (dense_col[None, :] < n),
            other=0.0,
        ).to(tl.float32)

        lo = min(bj, bk)
        hi = max(bj, bk)
        idx = _skew_block_offset(lo, hi, nb)
        base = skew_ptr + idx * stride_skew_block
        direct = tl.load(
            base + offs_k[:, None] * stride_skew_row + rel_n[None, :] * stride_skew_col,
        )
        trans = tl.load(
            base + rel_n[None, :] * stride_skew_row + offs_k[:, None] * stride_skew_col,
        )
        b = tl.where(bj > bk, -trans, direct)

        acc += tl.dot(a, b.to(tl.float32), allow_tf32=False)

    tl.store(
        out_ptr + offs_m[:, None] * stride_out_row + offs_n[None, :] * stride_out_col,
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def skew_skew_kernel(
    lhs_ptr,
    rhs_ptr,
    out_ptr,
    n,
    nb,
    stride_lhs_block,
    stride_lhs_row,
    stride_lhs_col,
    stride_rhs_block,
    stride_rhs_row,
    stride_rhs_col,
    stride_out_row,
    stride_out_col,
    BLOCK_B: tl.constexpr,
):
    bi = tl.program_id(0)
    bk = tl.program_id(1)

    row_base = bi * BLOCK_B
    col_base = bk * BLOCK_B

    offs_m = row_base + tl.arange(0, BLOCK_B)
    offs_n = col_base + tl.arange(0, BLOCK_B)
    rel_m = tl.arange(0, BLOCK_B)
    rel_n = tl.arange(0, BLOCK_B)
    mask_m = offs_m < n
    mask_n = offs_n < n

    acc = tl.zeros((BLOCK_B, BLOCK_B), dtype=tl.float32)

    for bj in range(nb):
        offs_k = tl.arange(0, BLOCK_B)

        lo_l = min(bi, bj)
        hi_l = max(bi, bj)
        idx_l = _skew_block_offset(lo_l, hi_l, nb)
        base_l = lhs_ptr + idx_l * stride_lhs_block
        direct_l = tl.load(
            base_l + rel_m[:, None] * stride_lhs_row + offs_k[None, :] * stride_lhs_col,
        )
        trans_l = tl.load(
            base_l + offs_k[None, :] * stride_lhs_row + rel_m[:, None] * stride_lhs_col,
        )
        a = tl.where(bi > bj, -trans_l, direct_l)

        lo_r = min(bj, bk)
        hi_r = max(bj, bk)
        idx_r = _skew_block_offset(lo_r, hi_r, nb)
        base_r = rhs_ptr + idx_r * stride_rhs_block
        direct_r = tl.load(
            base_r + offs_k[:, None] * stride_rhs_row + rel_n[None, :] * stride_rhs_col,
        )
        trans_r = tl.load(
            base_r + rel_n[None, :] * stride_rhs_row + offs_k[:, None] * stride_rhs_col,
        )
        b = tl.where(bj > bk, -trans_r, direct_r)

        acc += tl.dot(a.to(tl.float32), b.to(tl.float32), allow_tf32=False)

    tl.store(
        out_ptr + offs_m[:, None] * stride_out_row + offs_n[None, :] * stride_out_col,
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def dense_pair_skew_init_kernel(
    c_ptr,
    out_ptr,
    num_blocks,
    beta,
    stride_c_block,
    stride_c_row,
    stride_c_col,
    stride_out_block,
    stride_out_row,
    stride_out_col,
    HAS_C: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    block_id = tl.program_id(0)
    rel_m = tl.arange(0, BLOCK_B)
    rel_n = tl.arange(0, BLOCK_B)

    value = tl.zeros((BLOCK_B, BLOCK_B), dtype=tl.float32)
    if HAS_C:
        c_base = c_ptr + block_id * stride_c_block
        value = beta * tl.load(
            c_base + rel_m[:, None] * stride_c_row + rel_n[None, :] * stride_c_col,
        ).to(tl.float32)

    out_base = out_ptr + block_id * stride_out_block
    tl.store(
        out_base + rel_m[:, None] * stride_out_row + rel_n[None, :] * stride_out_col,
        value,
        mask=block_id < num_blocks,
    )


@triton.jit
def dense_pair_skew_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n,
    k,
    nb,
    alpha,
    stride_a_row,
    stride_a_col,
    stride_b_row,
    stride_b_col,
    stride_out_block,
    stride_out_row,
    stride_out_col,
    A_TRANSPOSE: tl.constexpr,
    B_TRANSPOSE: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    bi = tl.program_id(0)
    bj = tl.program_id(1)

    row_base = bi * BLOCK_B
    col_base = bj * BLOCK_B

    rel_m = tl.arange(0, BLOCK_B)
    rel_n = tl.arange(0, BLOCK_B)
    row_abs = row_base + rel_m
    col_abs = col_base + rel_n
    mask_m = row_abs < n
    mask_n = col_abs < n

    acc = tl.zeros((BLOCK_B, BLOCK_B), dtype=tl.float32)

    for kk in range(0, k, BLOCK_K):
        offs_k = kk + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k

        if A_TRANSPOSE:
            a = tl.load(
                a_ptr + row_abs[:, None] * stride_a_col + offs_k[None, :] * stride_a_row,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            a = tl.load(
                a_ptr + row_abs[:, None] * stride_a_row + offs_k[None, :] * stride_a_col,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)

        if B_TRANSPOSE:
            bt = tl.load(
                b_ptr + offs_k[:, None] * stride_b_row + col_abs[None, :] * stride_b_col,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            bt = tl.load(
                b_ptr + col_abs[None, :] * stride_b_row + offs_k[:, None] * stride_b_col,
                mask=mask_n[None, :] & mask_k[:, None],
                other=0.0,
            ).to(tl.float32)

        acc += tl.dot(a, bt, allow_tf32=False)

    if bi == bj:
        update = acc - tl.trans(acc)
        diag = rel_m[:, None] == rel_n[None, :]
        update = tl.where(diag, 0.0, update)
        idx_out = _skew_block_offset(bi, bi, nb)
    elif bi < bj:
        update = acc
        idx_out = _skew_block_offset(bi, bj, nb)
    else:
        update = -tl.trans(acc)
        idx_out = _skew_block_offset(bj, bi, nb)

    out_base = out_ptr + idx_out * stride_out_block
    tl.atomic_add(
        out_base + rel_m[:, None] * stride_out_row + rel_n[None, :] * stride_out_col,
        alpha * update,
        sem="relaxed",
    )


@triton.jit
def dense_pair_skew_sym_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    d_ptr,
    bi_ptr,
    bj_ptr,
    skew_out_ptr,
    sym_out_ptr,
    n,
    k,
    nb,
    alpha,
    beta,
    alpha2,
    beta2,
    stride_a_row,
    stride_a_col,
    stride_b_row,
    stride_b_col,
    stride_c_block,
    stride_c_row,
    stride_c_col,
    stride_d_block,
    stride_d_row,
    stride_d_col,
    stride_skew_block,
    stride_skew_row,
    stride_skew_col,
    stride_sym_block,
    stride_sym_row,
    stride_sym_col,
    A_TRANSPOSE: tl.constexpr,
    B_TRANSPOSE: tl.constexpr,
    HAS_C: tl.constexpr,
    WRITE_SYM: tl.constexpr,
    HAS_D: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    bi = tl.load(bi_ptr + pid)
    bj = tl.load(bj_ptr + pid)

    rel_m = tl.arange(0, BLOCK_B)
    rel_n = tl.arange(0, BLOCK_B)

    row_base_ij = bi * BLOCK_B
    col_base_ij = bj * BLOCK_B
    row_abs_ij = row_base_ij + rel_m
    col_abs_ij = col_base_ij + rel_n
    mask_row_ij = row_abs_ij < n
    mask_col_ij = col_abs_ij < n

    m_ij = tl.zeros((BLOCK_B, BLOCK_B), dtype=tl.float32)
    m_ji = tl.zeros((BLOCK_B, BLOCK_B), dtype=tl.float32)

    for kk in range(0, k, BLOCK_K):
        offs_k = kk + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k

        if A_TRANSPOSE:
            a_ij = tl.load(
                a_ptr + row_abs_ij[:, None] * stride_a_col + offs_k[None, :] * stride_a_row,
                mask=mask_row_ij[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            a_ij = tl.load(
                a_ptr + row_abs_ij[:, None] * stride_a_row + offs_k[None, :] * stride_a_col,
                mask=mask_row_ij[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)

        if B_TRANSPOSE:
            bt_ij = tl.load(
                b_ptr + offs_k[:, None] * stride_b_row + col_abs_ij[None, :] * stride_b_col,
                mask=mask_k[:, None] & mask_col_ij[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            bt_ij = tl.load(
                b_ptr + col_abs_ij[None, :] * stride_b_row + offs_k[:, None] * stride_b_col,
                mask=mask_col_ij[None, :] & mask_k[:, None],
                other=0.0,
            ).to(tl.float32)

        m_ij += tl.dot(a_ij, bt_ij, allow_tf32=False)

        if bi != bj:
            row_base_ji = bj * BLOCK_B
            col_base_ji = bi * BLOCK_B
            row_abs_ji = row_base_ji + rel_m
            col_abs_ji = col_base_ji + rel_n
            mask_row_ji = row_abs_ji < n
            mask_col_ji = col_abs_ji < n

            if A_TRANSPOSE:
                a_ji = tl.load(
                    a_ptr + row_abs_ji[:, None] * stride_a_col + offs_k[None, :] * stride_a_row,
                    mask=mask_row_ji[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
            else:
                a_ji = tl.load(
                    a_ptr + row_abs_ji[:, None] * stride_a_row + offs_k[None, :] * stride_a_col,
                    mask=mask_row_ji[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)

            if B_TRANSPOSE:
                bt_ji = tl.load(
                    b_ptr + offs_k[:, None] * stride_b_row + col_abs_ji[None, :] * stride_b_col,
                    mask=mask_k[:, None] & mask_col_ji[None, :],
                    other=0.0,
                ).to(tl.float32)
            else:
                bt_ji = tl.load(
                    b_ptr + col_abs_ji[None, :] * stride_b_row + offs_k[:, None] * stride_b_col,
                    mask=mask_col_ji[None, :] & mask_k[:, None],
                    other=0.0,
                ).to(tl.float32)

            m_ji += tl.dot(a_ji, bt_ji, allow_tf32=False)

    if bi == bj:
        y = m_ij - tl.trans(m_ij)
        diag = rel_m[:, None] == rel_n[None, :]
        y = tl.where(diag, 0.0, y)
    else:
        y = m_ij - tl.trans(m_ji)

    idx = _skew_block_offset(bi, bj, nb)
    sk = alpha * y
    if HAS_C:
        c_base = c_ptr + idx * stride_c_block
        c_block = tl.load(
            c_base + rel_m[:, None] * stride_c_row + rel_n[None, :] * stride_c_col,
        ).to(tl.float32)
        sk = sk + beta * c_block

    skew_base = skew_out_ptr + idx * stride_skew_block
    tl.store(
        skew_base + rel_m[:, None] * stride_skew_row + rel_n[None, :] * stride_skew_col,
        sk,
    )

    if WRITE_SYM:
        sym = alpha2 * (y * y)
        if HAS_D:
            d_base = d_ptr + idx * stride_d_block
            d_block = tl.load(
                d_base + rel_m[:, None] * stride_d_row + rel_n[None, :] * stride_d_col,
            ).to(tl.float32)
            sym = sym + beta2 * d_block
        sym_base = sym_out_ptr + idx * stride_sym_block
        tl.store(
            sym_base + rel_m[:, None] * stride_sym_row + rel_n[None, :] * stride_sym_col,
            sym,
        )


def _launch_tile(n_dim: int, tile: int) -> int:
    return triton.cdiv(n_dim, tile)


def _cast_output(tensor: torch.Tensor, out_dtype: torch.dtype | None) -> torch.Tensor:
    if out_dtype is None:
        return tensor
    return tensor.to(out_dtype)


def skew_dense_triton(
    skew_packed: torch.Tensor,
    dense: torch.Tensor,
    n: int,
    block_size: int,
    *,
    out_dtype: torch.dtype | None = None,
    tile: int | None = None,
) -> torch.Tensor:
    if skew_packed.ndim != 3:
        raise ValueError("skew_packed must have shape (num_blocks, B, B)")
    if dense.shape[0] != n:
        raise ValueError(f"dense rows {dense.shape[0]} must equal skew size {n}")
    k = dense.shape[1]
    nb = n // block_size
    tile = tile or tile_size_for_block(block_size)
    out = torch.empty((n, k), device=dense.device, dtype=torch.float32)

    grid = (nb, _launch_tile(k, tile))
    skew_dense_kernel[grid](
        skew_packed,
        dense,
        out,
        n,
        k,
        nb,
        skew_packed.stride(0),
        skew_packed.stride(1),
        skew_packed.stride(2),
        dense.stride(0),
        dense.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_B=block_size,
        BLOCK_N=tile,
        BLOCK_K=tile,
        num_warps=4 if tile <= 32 else 8,
    )
    return _cast_output(out, out_dtype or dense.dtype)


def dense_skew_triton(
    dense: torch.Tensor,
    skew_packed: torch.Tensor,
    n: int,
    block_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    m = dense.shape[0]
    if dense.shape[1] != n:
        raise ValueError(f"dense cols {dense.shape[1]} must equal skew size {n}")
    nb = n // block_size
    out = torch.empty((m, n), device=dense.device, dtype=torch.float32)

    grid = (triton.cdiv(m, block_size), nb)
    dense_skew_kernel[grid](
        dense,
        skew_packed,
        out,
        m,
        n,
        nb,
        dense.stride(0),
        dense.stride(1),
        skew_packed.stride(0),
        skew_packed.stride(1),
        skew_packed.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_B=block_size,
        num_warps=4 if block_size <= 32 else 8,
    )
    return _cast_output(out, out_dtype or dense.dtype)


def skew_skew_triton(
    lhs_packed: torch.Tensor,
    rhs_packed: torch.Tensor,
    n: int,
    block_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    nb = n // block_size
    out = torch.empty((n, n), device=lhs_packed.device, dtype=torch.float32)

    grid = (nb, nb)
    skew_skew_kernel[grid](
        lhs_packed,
        rhs_packed,
        out,
        n,
        nb,
        lhs_packed.stride(0),
        lhs_packed.stride(1),
        lhs_packed.stride(2),
        rhs_packed.stride(0),
        rhs_packed.stride(1),
        rhs_packed.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_B=block_size,
        num_warps=8,
    )
    return _cast_output(out, out_dtype or lhs_packed.dtype)


def dense_pair_skew_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    n: int,
    k: int,
    block_size: int,
    c_packed: torch.Tensor | None = None,
    d_packed: torch.Tensor | None = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    alpha2: float = 1.0,
    beta2: float = 0.0,
    a_transpose: bool = False,
    b_transpose: bool = False,
    out: torch.Tensor | None = None,
    out_sym: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    from skew_matmul.layout import num_skew_blocks

    nb = n // block_size
    tile = tile_size_for_block(block_size)
    write_sym = d_packed is not None
    target = out_dtype or (out.dtype if out is not None else a.dtype)
    sym_target = out_dtype or (
        out_sym.dtype if out_sym is not None else (d_packed.dtype if d_packed is not None else target)
    )
    total_blocks = num_skew_blocks(n, block_size)
    expected = (total_blocks, block_size, block_size)

    if out is None:
        skew_work = torch.empty(expected, device=a.device, dtype=torch.float32)
    else:
        if tuple(out.shape) != expected:
            raise ValueError(f"expected out shape {expected}, got {tuple(out.shape)}")
        skew_work = out if out.dtype == torch.float32 else torch.empty(expected, device=a.device, dtype=torch.float32)

    sym_work: torch.Tensor | None = None
    if write_sym:
        if out_sym is None:
            sym_work = torch.empty(expected, device=a.device, dtype=torch.float32)
        else:
            if tuple(out_sym.shape) != expected:
                raise ValueError(f"expected out_sym shape {expected}, got {tuple(out_sym.shape)}")
            sym_work = (
                out_sym if out_sym.dtype == torch.float32 else torch.empty(expected, device=a.device, dtype=torch.float32)
            )

    c_arg = c_packed if c_packed is not None else a
    if not write_sym:
        # Skew-only favors parallelism: NB^2 one-dot programs plus cheap atomics
        # is faster than canonical NB(NB+1)/2 programs that serialize two dots.
        dense_pair_skew_init_kernel[(total_blocks,)](
            c_arg,
            skew_work,
            total_blocks,
            beta if c_packed is not None else 0.0,
            c_arg.stride(0) if c_packed is not None else 0,
            c_arg.stride(1) if c_packed is not None else 0,
            c_arg.stride(2) if c_packed is not None else 0,
            skew_work.stride(0),
            skew_work.stride(1),
            skew_work.stride(2),
            HAS_C=c_packed is not None,
            BLOCK_B=block_size,
            num_warps=4 if block_size <= 32 else 8,
        )
        dense_pair_skew_kernel[(nb, nb)](
            a,
            b,
            skew_work,
            n,
            k,
            nb,
            alpha,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            skew_work.stride(0),
            skew_work.stride(1),
            skew_work.stride(2),
            A_TRANSPOSE=a_transpose,
            B_TRANSPOSE=b_transpose,
            BLOCK_B=block_size,
            BLOCK_K=tile,
            num_warps=4 if block_size <= 32 else 8,
        )
    else:
        # With D, the canonical fused kernel assembles each full Y block once
        # and writes both skew and symmetric outputs while Y is still in registers.
        bi_coords, bj_coords = canonical_block_coords_tensors(nb, a.device)
        d_arg = d_packed if d_packed is not None else a
        sym_arg = sym_work if sym_work is not None else a
        dense_pair_skew_sym_kernel[(total_blocks,)](
            a,
            b,
            c_arg,
            d_arg,
            bi_coords,
            bj_coords,
            skew_work,
            sym_arg,
            n,
            k,
            nb,
            alpha,
            beta if c_packed is not None else 0.0,
            alpha2,
            beta2 if d_packed is not None else 0.0,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c_arg.stride(0) if c_packed is not None else 0,
            c_arg.stride(1) if c_packed is not None else 0,
            c_arg.stride(2) if c_packed is not None else 0,
            d_arg.stride(0) if d_packed is not None else 0,
            d_arg.stride(1) if d_packed is not None else 0,
            d_arg.stride(2) if d_packed is not None else 0,
            skew_work.stride(0),
            skew_work.stride(1),
            skew_work.stride(2),
            sym_arg.stride(0) if sym_work is not None else 0,
            sym_arg.stride(1) if sym_work is not None else 0,
            sym_arg.stride(2) if sym_work is not None else 0,
            A_TRANSPOSE=a_transpose,
            B_TRANSPOSE=b_transpose,
            HAS_C=c_packed is not None,
            WRITE_SYM=True,
            HAS_D=True,
            BLOCK_B=block_size,
            BLOCK_K=tile,
            num_warps=4 if block_size <= 32 else 8,
        )

    skew_result = _cast_output(skew_work, target)
    if out is None:
        skew_out = skew_result
    elif skew_work is not out:
        out.copy_(skew_result)
        skew_out = out
    elif target != torch.float32:
        out.copy_(skew_result)
        skew_out = out
    else:
        skew_out = out

    if not write_sym:
        return skew_out

    assert sym_work is not None
    sym_result = _cast_output(sym_work, sym_target)
    if out_sym is None:
        sym_out = sym_result
    elif sym_work is not out_sym:
        out_sym.copy_(sym_result)
        sym_out = out_sym
    elif sym_target != torch.float32:
        out_sym.copy_(sym_result)
        sym_out = out_sym
    else:
        sym_out = out_sym
    return skew_out, sym_out
