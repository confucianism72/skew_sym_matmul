from __future__ import annotations

import pytest
import torch

from skew_matmul import dense_skew, pack_skew_dense, skew_dense, skew_skew, unpack_skew_dense
from skew_matmul.layout import num_block_rows, skew_block_offset
from skew_matmul.baseline import dense_skew_baseline, skew_dense_baseline, skew_skew_baseline
from tests.conftest import make_random_skew_dense, make_random_skew_packed, tolerance_for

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
