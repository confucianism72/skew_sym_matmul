# skew-matmul

Block-compressed skew-symmetric matrix multiplication implemented with Triton.

Forward-only packed operators for memory-efficient optimizer and linear-algebra
workloads on CUDA. This library is intentionally **not** a general training
framework: there is no autograd support.

## Features

- Canonical upper-triangular block storage for an `N x N` skew matrix
- Four forward-only operators:
  - `skew_dense`: `A_skew @ X_dense`
  - `dense_skew`: `X_dense @ A_skew`
  - `skew_skew`: `A_skew @ B_skew`
  - `dense_pair_skew`: pack skew `alpha * (A @ B.T - B @ A.T) + beta * C`, and
    optional symmetric `alpha2 * (Y ** 2) + beta2 * D` with elementwise square
- Canonical symmetric packed storage (same block layout as skew, positive transpose mirror)
- Input/output dtypes: `fp32`, `fp16`, `bf16`
- Internal accumulation in `fp32`
- PyTorch dense baselines for correctness and speed comparison
- Benchmark CLI and Nsight Compute profiling scripts

## Install

From a git checkout:

```bash
git clone https://github.com/wenhe123/skew_matmul.git
cd skew_matmul
pip install -e ".[dev]"
```

Requirements: Python >= 3.10, CUDA, PyTorch >= 2.1, Triton >= 3.0.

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

## Paper-oriented example

For optimizer-style code that maintains a skew-symmetric state matrix, compare a
dense `N x N` update with the packed in-place path:

```python
import torch
from skew_matmul import dense_pair_skew, num_skew_blocks

n, k, block_size = 4096, 512, 32
dtype = torch.float16
alpha, beta = 1.0, 0.99

a = torch.randn(n, k, device="cuda", dtype=dtype)
b = torch.randn(n, k, device="cuda", dtype=dtype)

# Allocate packed state once; reuse every optimizer step.
state = torch.zeros(num_skew_blocks(n, block_size), block_size, block_size, device="cuda", dtype=dtype)

# Fused update: alpha * (A @ B.T - B @ A.T) + beta * state
dense_pair_skew(a, b, state, alpha=alpha, beta=beta, block_size=block_size, out=state)

# Optional symmetric side state:
# skew_out, sym_out = dense_pair_skew(..., d=sym_state, alpha2=1.0, beta2=0.99, out_sym=sym_state)
```

Naive dense equivalent:

```python
product = a @ b.transpose(-1, -2)
update = alpha * (product - product.transpose(-1, -2))
state_dense = update + beta * state_dense  # state_dense is (N, N)
```

Run the full memory comparison script:

```bash
python examples/optimizer_skew_state.py
```

See also [docs/API.md](docs/API.md) for the complete API reference.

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

## Memory savings

For fp16/bf16/fp32 element size `s`:

| Storage | Bytes |
|---------|-------|
| Dense skew `N x N` | `N^2 * s` |
| Packed skew | `(NB * (NB + 1) / 2) * B^2 * s` |

Example for `N=4096`, `B=32`, fp16:

| Path | Approx. size |
|------|--------------|
| Dense state | 32 MiB |
| Packed state | ~16.5 MiB |

Benchmarks also report `peak MiB` during an update step. The packed Triton path
avoids materializing dense `N x N` intermediates, which is usually the dominant
memory win in optimizer loops.

`dense_pair_skew` uses a hybrid Triton strategy. The skew-only path keeps the
`NB x NB` one-dot grid because it exposes more GPU parallelism and the atomics are
cheap. When a symmetric `D` state is requested, the kernel switches to a
canonical `NB(NB+1)/2` fused grid so it can write `Y⊙Y + D` while each `Y` block
is still in registers, avoiding an intermediate packed `Y` read/write.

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

## Limitations

- CUDA only
- Forward-only; no autograd
- `N` and `block_size` must be powers of two, and `N` must be divisible by `block_size`
- `block_size` defaults to `32` and is chosen manually (no autotune)
- `dense_pair_skew` optimizes for packed output and peak memory, not raw cuBLAS latency

## Citation

If you use this software in academic work, please cite the repository. Metadata
is provided in [CITATION.cff](CITATION.cff). Example BibTeX:

```bibtex
@software{skew_matmul,
  author = {He Wen},
  title = {skew-matmul: Block-compressed skew-symmetric matrix multiplication with Triton},
  url = {https://github.com/wenhe123/skew_matmul},
  version = {0.1.0},
  year = {2026},
  license = {MIT}
}
```

## Contact

- He Wen — `wen-h21@mails.tsinghua.edu.cn`, `wenhe.123@bytedance.com`

## License

MIT License. See [LICENSE](LICENSE).
