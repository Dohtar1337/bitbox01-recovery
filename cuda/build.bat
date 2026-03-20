@echo off
REM ═══════════════════════════════════════════════════════════════
REM  Build CUDA PBKDF2 library for Windows
REM  Requires: NVIDIA CUDA Toolkit (nvcc in PATH)
REM
REM  Usage: build.bat
REM  Output: pbkdf2_gpu.dll
REM ═══════════════════════════════════════════════════════════════

echo [BUILD] Checking for CUDA compiler...
where nvcc >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] nvcc not found! Install CUDA Toolkit from:
    echo         https://developer.nvidia.com/cuda-downloads
    echo         Then add to PATH: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin
    exit /b 1
)

echo [BUILD] Compiling CUDA kernel...
echo [BUILD] Target architectures: SM 5.0 through 8.9 (Maxwell to Ada Lovelace)

nvcc -O3 --shared ^
    -gencode arch=compute_50,code=sm_50 ^
    -gencode arch=compute_61,code=sm_61 ^
    -gencode arch=compute_70,code=sm_70 ^
    -gencode arch=compute_75,code=sm_75 ^
    -gencode arch=compute_80,code=sm_80 ^
    -gencode arch=compute_86,code=sm_86 ^
    -gencode arch=compute_89,code=sm_89 ^
    -o pbkdf2_gpu.dll ^
    pbkdf2_gpu.cu

if %ERRORLEVEL% neq 0 (
    echo [ERROR] Compilation failed!
    echo.
    echo If you get architecture errors, try building for your specific GPU only:
    echo   For RTX 6000 Ada:  nvcc -O3 --shared -arch=sm_89 -o pbkdf2_gpu.dll pbkdf2_gpu.cu
    echo   For RTX 4090:      nvcc -O3 --shared -arch=sm_89 -o pbkdf2_gpu.dll pbkdf2_gpu.cu
    echo   For RTX 3090:      nvcc -O3 --shared -arch=sm_86 -o pbkdf2_gpu.dll pbkdf2_gpu.cu
    echo   For RTX 2080:      nvcc -O3 --shared -arch=sm_75 -o pbkdf2_gpu.dll pbkdf2_gpu.cu
    echo   For GTX 1080:      nvcc -O3 --shared -arch=sm_61 -o pbkdf2_gpu.dll pbkdf2_gpu.cu
    exit /b 1
)

echo [BUILD] Success! Created pbkdf2_gpu.dll
echo [BUILD] Copy this file to the v4/ directory.
echo.

REM Quick sanity check
echo [BUILD] Checking library exports...
dumpbin /exports pbkdf2_gpu.dll 2>nul | findstr "gpu_" >nul 2>&1
if %ERRORLEVEL% equ 0 (
    echo [BUILD] Library exports verified OK.
) else (
    echo [BUILD] Warning: Could not verify exports (dumpbin not in PATH - this is OK)
)
