@echo off
REM Windows build script for GPUx CUDA miner.
REM Loads MSVC environment then invokes nvcc.

setlocal

REM Multi-arch fat binary covering Turing through Blackwell.
REM Override GPU_ARCH for a single-arch build (faster compile).
if "%GPU_ARCH%"=="" set GPU_ARCH=-gencode=arch=compute_75,code=sm_75 -gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_90,code=sm_90 -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_120,code=compute_120

REM Adjust if your VS install differs.
if "%VCVARS%"=="" set VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat

call "%VCVARS%" >nul 2>&1
if errorlevel 1 (
    echo ERROR: vcvars64.bat not found at "%VCVARS%"
    echo Set VCVARS env var to your MSVC vcvars64.bat path.
    exit /b 1
)

cd /d "%~dp0"

nvcc -O2 -std=c++17 -lineinfo -Xcompiler "/O2 /openmp" %GPU_ARCH% ^
     -o gpux_miner.exe ^
     gpux_miner.cu ^
     gpux_kernel.cu ^
     ../spec/gpux.c ^
     ../spec/blake2b.c ^
     ../spec/chacha20.c ^
     ../spec/aes_round.c ^
     ../spec/argon2.c

if errorlevel 1 (
    echo BUILD FAILED
    exit /b 1
)
echo BUILD OK -^> gpux_miner.exe
