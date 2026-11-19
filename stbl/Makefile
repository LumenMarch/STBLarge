NVCC ?= $(if $(shell command -v nvcc),nvcc,/usr/local/cuda/bin/nvcc)
ARCH ?= sm_121
FLAGS = -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC -I.

# the kernels: a compile unit per file (S10 of the generic-engine migration), their shared device code in ops/*.cuh
KERNEL_SRCS = $(wildcard ops/*.cu models/*/kernels_*.cu)
KERNEL_HDRS = $(wildcard ops/*.cuh)
SPLIT_SRCS = $(wildcard core/*.cu core/*.h core/*.cuh models/*/*.cu models/*/*.h)  # scripts/split_engine.py

libstbl.so: $(KERNEL_SRCS) $(KERNEL_HDRS) model.cu safetensors.cpp kernels.h prefill.cuh session.cuh safetensors.h stbl.h $(SPLIT_SRCS)
	$(NVCC) $(FLAGS) -shared $(KERNEL_SRCS) model.cu safetensors.cpp -o $@ -lcuda -Xlinker --no-undefined

clean:
	rm -f libstbl.so
