NVCC ?= $(if $(shell command -v nvcc),nvcc,/usr/local/cuda/bin/nvcc)
ARCH ?= sm_121
FLAGS = -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC

SPLIT_SRCS = $(wildcard core/*.cu core/*.h core/*.cuh ops/*.cu ops/*.cuh models/*/*.cu models/*/*.h)  # scripts/split_engine.py

libstbl.so: kernels.cu model.cu safetensors.cpp kernels.h prefill_kernels.cuh prefill_host.cuh prefill.cuh session.cuh safetensors.h stbl.h $(SPLIT_SRCS)
	$(NVCC) $(FLAGS) -shared kernels.cu model.cu safetensors.cpp -o $@ -lcuda -Xlinker --no-undefined

clean:
	rm -f libstbl.so
