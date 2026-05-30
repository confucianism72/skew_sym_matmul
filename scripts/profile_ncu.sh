#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NCU="${ROOT}/tools/ncu/bin/ncu"
PROFILE_DIR="${ROOT}/profiles"

OP="${1:-skew_dense}"
N="${2:-512}"
BLOCK_SIZE="${3:-32}"
DTYPE="${4:-fp16}"
K="${5:-512}"

if [[ ! -x "${NCU}" ]]; then
  echo "ncu not found. Run scripts/install_ncu.sh first." >&2
  exit 1
fi

mkdir -p "${PROFILE_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
TAG="${OP}_N${N}_B${BLOCK_SIZE}_${DTYPE}_K${K}_${STAMP}"
REP="${PROFILE_DIR}/${TAG}.ncu-rep"
TXT="${PROFILE_DIR}/${TAG}.txt"

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

CMD=(python3 - <<PY
import torch
from skew_matmul.ops import dense_skew, skew_dense, skew_skew
from tests.conftest import make_random_skew_packed

dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}["${DTYPE}"]
n, k, b = ${N}, ${K}, ${BLOCK_SIZE}
skew = make_random_skew_packed(n, b, dtype, "cuda")
dense_nk = torch.randn((n, k), device="cuda", dtype=dtype)
dense_mk = torch.randn((n, n), device="cuda", dtype=dtype)
op = "${OP}"

if op == "skew_dense":
    skew_dense(skew, dense_nk, block_size=b, out_dtype=dtype, use_triton=True)
elif op == "dense_skew":
    dense_skew(dense_mk, skew, block_size=b, out_dtype=dtype, use_triton=True)
elif op == "skew_skew":
    skew_skew(skew, make_random_skew_packed(n, b, dtype, "cuda"), n=n, block_size=b, out_dtype=dtype, use_triton=True)
else:
    raise SystemExit(f"unsupported op: {op}")
PY
)

"${NCU}" \
  --set full \
  --target-processes all \
  --kernel-name-base demangled \
  --export "${REP}" \
  --force-overwrite \
  "${CMD[@]}"

"${NCU}" --import "${REP}" --page details --csv > "${TXT}" || true

echo "Wrote ${REP}"
echo "Wrote ${TXT}"
