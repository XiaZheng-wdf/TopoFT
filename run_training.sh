#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_IDS=""
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [[ "${ARGS[$i]}" == "--gpu-ids" ]]; then GPU_IDS="${ARGS[$((i+1))]}"; fi
done
if [[ -z "$GPU_IDS" ]]; then echo "--gpu-ids is required" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export PYTHONDONTWRITEBYTECODE=1
export ATTN_BACKEND="${ATTN_BACKEND:-sdpa}"
export SPARSE_ATTN_BACKEND="${SPARSE_ATTN_BACKEND:-$ATTN_BACKEND}"
export TOPOFT_NATIVE_THREADS="${TOPOFT_NATIVE_THREADS:-1}"
export TOPOFT_NATIVE_MAX_EDGE_INCIDENCE="${TOPOFT_NATIVE_MAX_EDGE_INCIDENCE:-64}"
IFS=',' read -r -a GPU_ARRAY <<< "$GPU_IDS"
NATIVE_PREFIX="${TOPOFT_NATIVE_ROOT:+$TOPOFT_NATIVE_ROOT:}"
export PYTHONPATH="${NATIVE_PREFIX}$PACKAGE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${TOPOFT_RUNTIME_ROOT:+$TOPOFT_RUNTIME_ROOT/bin/python}"
PYTHON_BIN="${PYTHON_BIN:-python}"
TORCHRUN_BIN="${TOPOFT_RUNTIME_ROOT:+$TOPOFT_RUNTIME_ROOT/bin/torchrun}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
if [[ -n "${TOPOFT_EXPECTED_CUDA_CC:-}" ]]; then
  "$PYTHON_BIN" -c 'import os, torch; expected=tuple(map(int, os.environ["TOPOFT_EXPECTED_CUDA_CC"].split("."))); actual=[torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]; assert actual and all(x == expected for x in actual), f"runtime/GPU mismatch: expected={expected}, actual={actual}"'
fi
exec "$TORCHRUN_BIN" --standalone --nproc_per_node="${#GPU_ARRAY[@]}" "$PACKAGE_ROOT/train.py" "$@"
