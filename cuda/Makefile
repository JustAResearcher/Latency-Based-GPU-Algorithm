# GPUx CUDA build (Linux/WSL/macOS).
# For Windows-native MSVC + CUDA 13.2, use ../bench/build.ps1 instead.

NVCC      ?= nvcc
CXX       ?= g++
CC        ?= gcc

# Multi-arch fat binary covering Turing through Blackwell.
# Override GPU_ARCH for a single-arch build (faster compile).
GPU_ARCH  ?= -gencode=arch=compute_75,code=sm_75 \
             -gencode=arch=compute_80,code=sm_80 \
             -gencode=arch=compute_86,code=sm_86 \
             -gencode=arch=compute_89,code=sm_89 \
             -gencode=arch=compute_90,code=sm_90 \
             -gencode=arch=compute_120,code=sm_120 \
             -gencode=arch=compute_120,code=compute_120

NVCC_FLAGS = -O2 -std=c++17 -lineinfo \
             -Xcompiler "-O3 -mfma -fopenmp" \
             $(GPU_ARCH)

LDFLAGS    = -lm -Xcompiler "-fopenmp"

SPEC_C := \
  ../spec/gpux.c \
  ../spec/blake2b.c \
  ../spec/chacha20.c \
  ../spec/aes_round.c \
  ../spec/argon2.c

SRCS := \
  gpux_miner.cu \
  gpux_kernel.cu \
  $(SPEC_C)

all: gpux_miner

gpux_miner: $(SRCS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $(SRCS) $(LDFLAGS)

verify: gpux_miner
	./gpux_miner verify

info: gpux_miner
	./gpux_miner info

bench: gpux_miner
	./gpux_miner bench 30

clean:
	rm -f gpux_miner

.PHONY: all verify info bench clean
