NVCC ?= nvcc
ARCH ?= sm_121
FLAGS = -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC

libstbl.so: kernels.cu model.cu gguf.cpp safetensors.cpp kernels.h prefill_kernels.cuh prefill_host.cuh prefill.cuh session.cuh gguf.h safetensors.h stbl.h
	$(NVCC) $(FLAGS) -shared kernels.cu model.cu gguf.cpp safetensors.cpp -o $@ -lcuda -Xlinker --no-undefined

clean:
	rm -f libstbl.so
