from __future__ import annotations

import pytest
import torch

from skew_matmul import (
    dense_pair_skew,
    dense_skew,
    pack_skew_dense,
    pack_symmetric_dense,
    skew_dense,
    skew_skew,
    unpack_skew_dense,
    unpack_symmetric_dense,
)
from skew_matmul.layout import num_block_rows, skew_block_offset
from skew_matmul.baseline import (
    dense_pair_skew_baseline,
    dense_pair_skew_sym_baseline,
    dense_skew_baseline,
    skew_dense_baseline,
    skew_skew_baseline,
)
from tests.conftest import (
    make_random_skew_dense,
    make_random_skew_packed,
    make_random_symmetric_dense,
    make_random_symmetric_packed,
    tolerance_for,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("n,block_size", [(64, 16), (128, 32), (256, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_pack_unpack_roundtrip(n: int, block_size: int, dtype: torch.dtype) -> None:
    dense = make_random_skew_dense(n, dtype, "cuda")
    packed = pack_skew_dense(dense, block_size, out_dtype=dtype)
    restored = unpack_skew_dense(packed, n, block_size, out_dtype=dtype)
    torch.testing.assert_close(restored, dense, rtol=0, atol=0)


@pytest.mark.parametrize("n,block_size", [(64, 16), (128, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_packed_diagonal_blocks_are_full_skew(n: int, block_size: int, dtype: torch.dtype) -> None:
    dense = make_random_skew_dense(n, dtype, "cuda")
    packed = pack_skew_dense(dense, block_size, out_dtype=dtype)
    nb = num_block_rows(n, block_size)
    for bi in range(nb):
        rs, re = bi * block_size, (bi + 1) * block_size
        idx = skew_block_offset(bi, bi, nb)
        expected = dense[rs:re, rs:re]
        torch.testing.assert_close(packed[idx], expected, rtol=0, atol=0)
        # Diagonal blocks are full skew blocks, not strict upper-triangle-only storage.
        assert not torch.allclose(
            packed[idx],
            torch.triu(packed[idx].to(torch.float32), diagonal=1).to(dtype),
            rtol=0,
            atol=0,
        ) or block_size == 1


@pytest.mark.parametrize("n,k,block_size", [(64, 96, 16), (128, 64, 32), (256, 128, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_skew_dense_correctness(n: int, k: int, block_size: int, dtype: torch.dtype) -> None:
    skew = make_random_skew_packed(n, block_size, dtype, "cuda")
    dense = torch.randn((n, k), device="cuda", dtype=dtype)
    ref = skew_dense_baseline(skew, dense, n, block_size, out_dtype=dtype)
    out = skew_dense(skew, dense, block_size=block_size, out_dtype=dtype, use_triton=True)
    rtol, atol = tolerance_for(dtype)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("m,n,block_size", [(96, 64, 16), (64, 128, 32), (128, 256, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dense_skew_correctness(m: int, n: int, block_size: int, dtype: torch.dtype) -> None:
    skew = make_random_skew_packed(n, block_size, dtype, "cuda")
    dense = torch.randn((m, n), device="cuda", dtype=dtype)
    ref = dense_skew_baseline(dense, skew, n, block_size, out_dtype=dtype)
    out = dense_skew(dense, skew, block_size=block_size, out_dtype=dtype, use_triton=True)
    rtol, atol = tolerance_for(dtype)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("n,block_size", [(64, 16), (128, 32), (256, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_skew_skew_correctness(n: int, block_size: int, dtype: torch.dtype) -> None:
    gen1 = torch.Generator(device="cuda")
    gen1.manual_seed(1)
    gen2 = torch.Generator(device="cuda")
    gen2.manual_seed(2)
    lhs = make_random_skew_packed(n, block_size, dtype, "cuda", generator=gen1)
    rhs = make_random_skew_packed(n, block_size, dtype, "cuda", generator=gen2)
    ref = skew_skew_baseline(lhs, rhs, n, block_size, out_dtype=dtype)
    out = skew_skew(lhs, rhs, n=n, block_size=block_size, out_dtype=dtype, use_triton=True)
    rtol, atol = tolerance_for(dtype)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


def _make_logical_pair(
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_transpose: bool,
    b_transpose: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(123)
    a_logical = torch.randn((n, k), device="cuda", dtype=dtype, generator=gen)
    b_logical = torch.randn((n, k), device="cuda", dtype=dtype, generator=gen)
    a = a_logical.transpose(0, 1).contiguous() if a_transpose else a_logical
    b = b_logical.transpose(0, 1).contiguous() if b_transpose else b_logical
    return a, b


@pytest.mark.parametrize("n,k,block_size", [(64, 32, 16), (128, 96, 32), (256, 64, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("a_transpose,b_transpose", [(False, False), (False, True), (True, False), (True, True)])
def test_dense_pair_skew_correctness(
    n: int,
    k: int,
    block_size: int,
    dtype: torch.dtype,
    a_transpose: bool,
    b_transpose: bool,
) -> None:
    a, b = _make_logical_pair(n, k, dtype, a_transpose=a_transpose, b_transpose=b_transpose)
    ref = dense_pair_skew_baseline(
        a,
        b,
        n,
        block_size,
        out_dtype=dtype,
        a_transpose=a_transpose,
        b_transpose=b_transpose,
    )
    out = dense_pair_skew(
        a,
        b,
        block_size=block_size,
        out_dtype=dtype,
        a_transpose=a_transpose,
        b_transpose=b_transpose,
        use_triton=True,
    )
    rtol, atol = tolerance_for(dtype)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("n,k,block_size", [(64, 32, 16), (128, 96, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dense_pair_skew_with_c(n: int, k: int, block_size: int, dtype: torch.dtype) -> None:
    a, b = _make_logical_pair(n, k, dtype, a_transpose=False, b_transpose=False)
    c = make_random_skew_packed(n, block_size, dtype, "cuda")
    alpha, beta = 0.75, 0.25
    ref = dense_pair_skew_baseline(a, b, n, block_size, c, alpha=alpha, beta=beta, out_dtype=dtype)
    out = dense_pair_skew(
        a,
        b,
        c,
        alpha=alpha,
        beta=beta,
        block_size=block_size,
        out_dtype=dtype,
        use_triton=True,
    )
    rtol, atol = tolerance_for(dtype)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dense_pair_skew_out_reuse(dtype: torch.dtype) -> None:
    n, k, block_size = 128, 64, 32
    a, b = _make_logical_pair(n, k, dtype, a_transpose=False, b_transpose=True)
    out = torch.empty(
        (num_block_rows(n, block_size) * (num_block_rows(n, block_size) + 1) // 2, block_size, block_size),
        device="cuda",
        dtype=dtype,
    )
    out.fill_(1.0)
    result = dense_pair_skew(
        a,
        b,
        block_size=block_size,
        b_transpose=True,
        out=out,
        out_dtype=dtype,
        use_triton=True,
    )
    assert result is out
    ref = dense_pair_skew_baseline(a, b, n, block_size, out_dtype=dtype, b_transpose=True)
    rtol, atol = tolerance_for(dtype)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


def test_dense_pair_skew_diagonal_blocks_are_full_skew() -> None:
    n, k, block_size, dtype = 128, 96, 32, torch.float16
    a, b = _make_logical_pair(n, k, dtype, a_transpose=True, b_transpose=False)
    ref = dense_pair_skew_baseline(a, b, n, block_size, out_dtype=dtype, a_transpose=True)
    packed = dense_pair_skew(a, b, block_size=block_size, a_transpose=True, out_dtype=dtype, use_triton=True)
    ref_dense = unpack_skew_dense(ref, n, block_size, out_dtype=torch.float32)
    out_dense = unpack_skew_dense(packed, n, block_size, out_dtype=torch.float32)
    nb = num_block_rows(n, block_size)
    for bi in range(nb):
        rs, re = bi * block_size, (bi + 1) * block_size
        expected = ref_dense[rs:re, rs:re]
        idx = skew_block_offset(bi, bi, nb)
        torch.testing.assert_close(packed[idx].to(torch.float32), expected, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(out_dense[rs:re, rs:re], expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("n,block_size", [(64, 16), (128, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_symmetric_pack_unpack_roundtrip(n: int, block_size: int, dtype: torch.dtype) -> None:
    dense = make_random_symmetric_dense(n, dtype, "cuda")
    packed = pack_symmetric_dense(dense, block_size, out_dtype=dtype)
    restored = unpack_symmetric_dense(packed, n, block_size, out_dtype=dtype)
    torch.testing.assert_close(restored, dense, rtol=0, atol=0)


@pytest.mark.parametrize("n,k,block_size", [(64, 32, 16), (128, 96, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("a_transpose,b_transpose", [(False, False), (False, True), (True, False), (True, True)])
def test_dense_pair_skew_with_d(
    n: int,
    k: int,
    block_size: int,
    dtype: torch.dtype,
    a_transpose: bool,
    b_transpose: bool,
) -> None:
    a, b = _make_logical_pair(n, k, dtype, a_transpose=a_transpose, b_transpose=b_transpose)
    c = make_random_skew_packed(n, block_size, dtype, "cuda")
    d = make_random_symmetric_packed(n, block_size, dtype, "cuda")
    alpha, beta, alpha2, beta2 = 0.75, 0.25, 0.5, 0.125
    ref_skew, ref_sym = dense_pair_skew_sym_baseline(
        a,
        b,
        n,
        block_size,
        d,
        c,
        alpha=alpha,
        beta=beta,
        alpha2=alpha2,
        beta2=beta2,
        a_transpose=a_transpose,
        b_transpose=b_transpose,
        out_dtype=dtype,
    )
    out_skew, out_sym = dense_pair_skew(
        a,
        b,
        c,
        d=d,
        alpha=alpha,
        beta=beta,
        alpha2=alpha2,
        beta2=beta2,
        block_size=block_size,
        a_transpose=a_transpose,
        b_transpose=b_transpose,
        out_dtype=dtype,
        use_triton=True,
    )
    rtol, atol = tolerance_for(dtype)
    torch.testing.assert_close(out_skew, ref_skew, rtol=rtol, atol=atol)
    torch.testing.assert_close(out_sym, ref_sym, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dense_pair_skew_out_sym_reuse(dtype: torch.dtype) -> None:
    n, k, block_size = 128, 64, 32
    a, b = _make_logical_pair(n, k, dtype, a_transpose=False, b_transpose=True)
    c = make_random_skew_packed(n, block_size, dtype, "cuda")
    d = make_random_symmetric_packed(n, block_size, dtype, "cuda")
    d.fill_(1.0)
    d_input = d.clone()
    out_skew, out_sym = dense_pair_skew(
        a,
        b,
        c,
        d=d,
        alpha=0.5,
        beta=0.25,
        alpha2=0.75,
        beta2=0.125,
        block_size=block_size,
        b_transpose=True,
        out_sym=d,
        out_dtype=dtype,
        use_triton=True,
    )
    assert out_sym is d
    ref_skew, ref_sym = dense_pair_skew_sym_baseline(
        a,
        b,
        n,
        block_size,
        d_input,
        c,
        alpha=0.5,
        beta=0.25,
        alpha2=0.75,
        beta2=0.125,
        out_dtype=dtype,
        b_transpose=True,
    )
    rtol, atol = tolerance_for(dtype)
    torch.testing.assert_close(out_skew, ref_skew, rtol=rtol, atol=atol)
    torch.testing.assert_close(out_sym, ref_sym, rtol=rtol, atol=atol)
