# API Reference

Forward-only CUDA operators for block-compressed skew-symmetric matrices.
Internal accumulation uses `fp32`; outputs can be cast to `fp32`, `fp16`, or `bf16`.

## Scope

- **In scope:** packed skew storage, forward matmuls, fused skew updates via `dense_pair_skew`
- **Out of scope:** autograd, CPU execution, arbitrary sparse matrices

## Layout helpers

### `num_skew_blocks(n, block_size) -> int`

Number of stored upper-triangular blocks (including diagonal).

Returns `NB * (NB + 1) // 2` where `NB = n // block_size`.

### `skew_block_offset(bi, bj, nb) -> int`

Packed index for canonical block coordinates with `0 <= bi <= bj < nb`.

### `pack_skew_dense(matrix, block_size, *, out_dtype=None) -> Tensor`

Pack a dense `N x N` skew-symmetric matrix into canonical block storage.

| Argument | Shape / type | Notes |
|----------|--------------|-------|
| `matrix` | `(N, N)` | Must be square and skew-symmetric |
| `block_size` | `int` | Power of two; `N % block_size == 0` |
| `out_dtype` | optional dtype | Defaults to `matrix.dtype` |

**Returns:** `(num_skew_blocks(N, B), B, B)`

Off-diagonal blocks store the upper block directly. Diagonal blocks store the
full skew-symmetric `B x B` block with zero diagonal.

### `unpack_skew_dense(packed, n, block_size, *, out_dtype=None) -> Tensor`

Reconstruct dense `N x N` skew-symmetric storage from packed blocks.

| Argument | Shape / type | Notes |
|----------|--------------|-------|
| `packed` | `(num_blocks, B, B)` | Canonical packed tensor |
| `n` | `int` | Matrix dimension |
| `block_size` | `int` | Same block size used for packing |

**Returns:** `(N, N)`

### `pack_symmetric_dense(matrix, block_size, *, out_dtype=None) -> Tensor`

Pack a dense `N x N` symmetric matrix into the same canonical block layout as skew
storage (upper-triangular blocks including full diagonal blocks).

| Argument | Shape / type | Notes |
|----------|--------------|-------|
| `matrix` | `(N, N)` | Must be square and symmetric |
| `block_size` | `int` | Power of two; `N % block_size == 0` |

**Returns:** `(num_skew_blocks(N, B), B, B)`

Off-diagonal blocks store the upper block directly; the lower triangle is recovered
with `+stored.T` during unpack.

### `unpack_symmetric_dense(packed, n, block_size, *, out_dtype=None) -> Tensor`

Reconstruct dense `N x N` symmetric storage from canonical packed blocks.

**Returns:** `(N, N)`

## Operators

### `skew_dense(skew_packed, dense, *, block_size=None, out_dtype=None, use_triton=True) -> Tensor`

Compute `A_skew @ X_dense`.

| Argument | Shape | Notes |
|----------|-------|-------|
| `skew_packed` | `(num_blocks, B, B)` | Compressed skew matrix |
| `dense` | `(N, K)` | Right-hand dense operand |
| `block_size` | optional | Defaults to `32` |

**Returns:** `(N, K)`

### `dense_skew(dense, skew_packed, *, block_size=None, out_dtype=None, use_triton=True) -> Tensor`

Compute `X_dense @ A_skew`.

| Argument | Shape | Notes |
|----------|-------|-------|
| `dense` | `(M, N)` | Left-hand dense operand |
| `skew_packed` | `(num_blocks, B, B)` | Compressed skew matrix |

**Returns:** `(M, N)`

### `skew_skew(lhs_packed, rhs_packed, *, n, block_size=None, out_dtype=None, use_triton=True) -> Tensor`

Compute `A_skew @ B_skew`.

| Argument | Shape | Notes |
|----------|-------|-------|
| `lhs_packed` | `(num_blocks, B, B)` | Left packed skew matrix |
| `rhs_packed` | `(num_blocks, B, B)` | Right packed skew matrix |
| `n` | `int` | Logical matrix dimension |

**Returns:** dense `(N, N)` result

### `dense_pair_skew(a, b, c=None, *, d=None, alpha=1.0, beta=0.0, alpha2=1.0, beta2=0.0, block_size=None, a_transpose=False, b_transpose=False, out=None, out_sym=None, out_dtype=None, use_triton=True) -> Tensor | tuple[Tensor, Tensor]`

Compute packed skew output and optional symmetric output from `A` and `B`.

**Skew output:** `alpha * (A @ B.T - B @ A.T) + beta * C`

**Symmetric output (when `d` is provided):**
`alpha2 * ((A @ B.T - B @ A.T) ** 2) + beta2 * D` with elementwise square on the
raw skew term `Y = A @ B.T - B @ A.T`.

The Triton implementation uses a hybrid strategy. When `d is None`, it keeps an
`NB x NB` skew-only fast path: many one-dot programs expose more parallelism, and
the two atomic contributions per off-diagonal block are cheap in practice. When
`d` is provided, it switches to a canonical `NB(NB+1)/2` fused path: each program
assembles one full `Y` block and writes both skew and symmetric packed outputs
while `Y` is still in registers, avoiding an intermediate `Y` buffer and an
extra readback pass.

| Argument | Logical shape | Physical shape when transposed |
|----------|---------------|--------------------------------|
| `a` | `(N, K)` | `(K, N)` if `a_transpose=True` |
| `b` | `(N, K)` | `(K, N)` if `b_transpose=True` |
| `c` | packed skew or `None` | Same layout as skew output |
| `d` | packed symmetric or `None` | Same canonical layout as skew packed storage |

**Keyword arguments**

| Name | Default | Meaning |
|------|---------|---------|
| `alpha` | `1.0` | Scales the skew update term |
| `beta` | `0.0` | Scales `C`; ignored when `C is None` |
| `alpha2` | `1.0` | Scales `Y ** 2`; used when `d` is provided |
| `beta2` | `0.0` | Scales `D`; ignored when `d is None` |
| `block_size` | `32` | Block size `B` |
| `a_transpose` | `False` | Read logical rows/cols from transposed storage |
| `b_transpose` | `False` | Same for `B` |
| `out` | `None` | Optional reusable skew output buffer |
| `out_sym` | `None` | Optional reusable symmetric output; may alias `d` |
| `out_dtype` | input dtype | Output element type |
| `use_triton` | `True` | Use Triton on CUDA; otherwise PyTorch baseline |

**Returns**

- `d is None`: packed skew `(num_skew_blocks(N, B), B, B)`
- `d is not None`: `(skew_packed, sym_packed)`

**Errors**

- `A` and `B` must have matching logical `(N, K)`
- `C`, `D`, `out`, and `out_sym` must match packed shape for `(N, block_size)`
- Output buffers must be on the same device as `A`

## Block size rules

All operators resolve `block_size` via the same rules:

1. Default `block_size=32` when omitted
2. `block_size` must be a power of two
3. `N % block_size == 0`

There is no autotuning; choose `32` or `64` based on your benchmark.

## Memory formulas

Dense skew storage:

```text
bytes_dense = N * N * dtype_size
```

Packed skew storage:

```text
bytes_packed = num_skew_blocks(N, B) * B * B * dtype_size
             = (NB * (NB + 1) / 2) * B * B * dtype_size
```

Asymptotically, packed storage uses about half the memory of dense `N x N`.

## Baselines

The module `skew_matmul.baseline` exposes PyTorch reference implementations used
by tests and benchmarks. They are not part of the public import surface in
`skew_matmul.__init__`, but are stable enough for correctness checks:

- `dense_pair_skew_baseline`
- `dense_pair_skew_sym_baseline`
- `dense_pair_only_baseline`
- `skew_dense_baseline`
- `dense_skew_baseline`
- `skew_skew_baseline`
