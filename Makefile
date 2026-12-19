# Build all engines. ARCH=sm_75 targets the Tesla T4 (Kaggle); use sm_80/sm_90 for A100/H100.
ARCH ?= sm_75
NVCC ?= nvcc
NVFLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo
all: bin/mc_asian bin/var_engine bin/cpu_asian bin/cpu_c_scalar bin/cpu_c_simd bin/quant_cpu bin/quant_gpu
bin/mc_asian: src/mc_asian.cu src/common.h ; mkdir -p bin && $(NVCC) $(NVFLAGS) $< -lcurand -o $@
bin/var_engine: src/var_engine.cu src/common.h ; mkdir -p bin && $(NVCC) $(NVFLAGS) $< -lcublas -lcusolver -lcurand -o $@
bin/cpu_asian: src/cpu_asian.cpp src/common.h ; mkdir -p bin && g++ -O3 -march=native -std=c++17 -pthread $< -o $@
# plain C11 engine: scalar build (no vectorization, 1 lane) vs AVX2 SIMD + OpenMP build
bin/cpu_c_scalar: src/cpu_simd.c ; mkdir -p bin && gcc -std=gnu11 -O3 -fno-tree-vectorize $< -o $@ -lm
bin/cpu_c_simd: src/cpu_simd.c ; mkdir -p bin && gcc -std=gnu11 -O3 -march=native -ffast-math -fopenmp $< -o $@ -lm
bin/quant_cpu: src/quant_cpu.cpp src/bt_core.h ; mkdir -p bin && g++ -O3 -march=native -fopenmp -std=c++17 $< -o $@
bin/quant_gpu: src/quant_gpu.cu src/bt_core.h ; mkdir -p bin && $(NVCC) $(NVFLAGS) $< -o $@
clean: ; rm -rf bin
