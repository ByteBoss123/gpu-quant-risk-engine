# Build all engines. ARCH=sm_75 targets the Tesla T4 (Kaggle); use sm_80/sm_90 for A100/H100.
ARCH ?= sm_75
NVCC ?= nvcc
NVFLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo
all: bin/mc_asian bin/var_engine bin/cpu_asian
bin/mc_asian: src/mc_asian.cu src/common.h ; mkdir -p bin && $(NVCC) $(NVFLAGS) $< -lcurand -o $@
bin/var_engine: src/var_engine.cu src/common.h ; mkdir -p bin && $(NVCC) $(NVFLAGS) $< -lcublas -lcusolver -lcurand -o $@
bin/cpu_asian: src/cpu_asian.cpp src/common.h ; mkdir -p bin && g++ -O3 -march=native -std=c++17 -pthread $< -o $@
clean: ; rm -rf bin
