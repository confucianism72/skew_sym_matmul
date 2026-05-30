# skew-matmul

Block-compressed skew-symmetric matrix multiplication implemented with Triton.

## Features

- Canonical upper-triangular block storage for an `N x N` skew matrix
- Three forward-only operators:
  - `skew_dense`: `A_skew @ X_dense`
  - `dense_skew`: `X_dense @ A_skew`
  - `skew_skew`: `A_skew @ B_skew`
- `dense_pair_skew`: pack `alpha * (A @ B.T - B @ A.T) + beta * C` directly into skew storage
- Input/output dtypes: `fp32`, `fp16`, `bf16`
- Internal accumulation in `fp32`
- PyTorch dense baselines for correctness and speed comparison
- Benchmark CLI and Nsight Compute profiling scripts

## Layout

Let `NB = N / B`. Stored blocks correspond to block coordinates `(bi, bj)` with `bi <= bj`:

```text
offset(bi, bj) = bi * NB - bi * (bi - 1) // 2 + (bj - bi)
```

- Off-diagonal block `(bi, bj)`: stored directly; lower block is `-stored.T`
- Diagonal block `(bi, bi)`: store the full skew-symmetric `B x B` block with zero diagonal

Packed tensor shape:

```text
(NB * (NB + 1) // 2, B, B)
```

## Install

```bash
pip install -e ".[dev]"
```

## Quick start

```python
import torch
from skew_matmul import dense_pair_skew, pack_skew_dense, skew_dense

n, b, k = 512, 32, 512
dense_skew = torch.randn(n, n, device="cuda")
dense_skew = dense_skew - dense_skew.T
packed = pack_skew_dense(dense_skew, b)
x = torch.randn(n, k, device="cuda", dtype=torch.float16)
y = skew_dense(packed, x, block_size=b, out_dtype=torch.float16)

a = torch.randn(n, k, device="cuda", dtype=torch.float16)
b_mat = torch.randn(n, k, device="cuda", dtype=torch.float16)
out = dense_pair_skew(a, b_mat, block_size=b, out_dtype=torch.float16)
```

`dense_pair_skew` accepts logical `(N, K)` inputs. Set `a_transpose=True` or `b_transpose=True`
when the physical tensor is stored as `(K, N)`. Optional packed `C`, `alpha`, `beta`, and `out`
let you fuse accumulation and reuse output memory in place.

## Tests

```bash
pytest -q
```

## Benchmarks

```bash
python benchmarks/bench_ops.py --op all --n 256 512 1024 --block-size 32 64 --dtype fp16
python benchmarks/bench_ops.py --op dense_pair_skew --n 512 --k 512 --block-size 32 --dtype fp16
python benchmarks/bench_ops.py --op skew_dense --n 4096 --k 4096 --block-size 64 --dtype fp16 --csv profiles/bench.csv
```

The benchmark compares Triton kernels against three PyTorch reference paths:

- `baseline`: unpack compressed skew storage to dense `N x N`, then matmul
- `unpack`: unpack only (measures materialization overhead)
- `gemm`: matmul only with a pre-unpacked dense skew matrix (cuBLAS upper bound)

Example:

```bash
python benchmarks/bench_ops.py --op skew_dense --n 512 --block-size 32 --dtype fp16
```

`speedup` is reported for `triton` vs full `baseline`, and for `gemm` vs full `baseline`.
The table also reports `peak MiB`, measured with `torch.cuda.max_memory_allocated`
for each implementation independently. The `gemm` row includes the resident
pre-unpacked dense skew matrix, while `triton` keeps only the packed skew input.

## Profiling with Nsight Compute

Install locally into `tools/ncu/`:

```bash
bash scripts/install_ncu.sh
```

Profile one operator/shape:

```bash
bash scripts/profile_ncu.sh skew_dense 512 32 fp16 512
bash scripts/profile_ncu.sh dense_skew 1024 64 bf16 1024
bash scripts/profile_ncu.sh skew_skew 512 32 fp16 512
```

Reports are written to `profiles/`.

## Notes

- `N` and `B` must be powers of two, and `N` must be divisible by `B`
- First version is forward-only; no autograd support yet
- Benchmarks and profiling use a single GPU
