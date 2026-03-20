#!/bin/bash
# ═══════════════════════════════════════════════════════════════
#  Build CUDA PBKDF2 library for Linux
#  Requires: NVIDIA CUDA Toolkit (nvcc in PATH)
#
#  Usage: ./build.sh
#  Output: libpbkdf2_gpu.so
# ═══════════════════════════════════════════════════════════════

set -e

echo "[BUILD] Checking for CUDA compiler..."
if ! command -v nvcc &> /dev/null; then
    echo "[ERROR] nvcc not found! Install CUDA Toolkit:"
    echo "        sudo apt install nvidia-cuda-toolkit"
    echo "    or: https://developer.nvidia.com/cuda-downloads"
    exit 1
fi

NVCC_VERSION=$(nvcc --version | grep release | sed 's/.*release //' | sed 's/,.*//')
echo "[BUILD] Found nvcc version: $NVCC_VERSION"

echo "[BUILD] Compiling CUDA kernel..."
echo "[BUILD] Target architectures: SM 5.0 through 8.9"

nvcc -O3 -shared -Xcompiler -fPIC \
    -gencode arch=compute_50,code=sm_50 \
    -gencode arch=compute_61,code=sm_61 \
    -gencode arch=compute_70,code=sm_70 \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -o libpbkdf2_gpu.so \
    pbkdf2_gpu.cu

echo "[BUILD] Success! Created libpbkdf2_gpu.so"
echo "[BUILD] Copy to v4/ directory: cp libpbkdf2_gpu.so ../"

# Quick sanity check
echo "[BUILD] Checking library exports..."
if nm -D libpbkdf2_gpu.so 2>/dev/null | grep -q "gpu_bitbox_derive_seeds"; then
    echo "[BUILD] Library exports verified OK."
else
    echo "[BUILD] Warning: Could not verify exports (normal on some systems)"
fi
