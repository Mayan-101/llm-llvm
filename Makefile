CC        := clang
LLVM_LINK := llvm-link
OPT       := opt
BUILD     := build

KERNEL_SRCS := $(wildcard kernels/*/*.ll)
ENGINE_SRCS := src/gguf.c src/qwen.c src/main.c

MERGED_BC   := $(BUILD)/kernels.bc
OPT_BC      := $(BUILD)/kernels.opt.bc
KERNEL_OBJ  := $(BUILD)/kernels.o
KERNEL_LIB  := $(BUILD)/libkernels.a
KERNEL_SO   := $(BUILD)/libkernels.so

CFLAGS      := -O2 -march=native -Iinclude -Isrc -Wall -Wextra -pthread -mavx2 -mfma
MKL_FLAGS   := -DMKL_ILP64=0 -I/usr/include/mkl -lmkl_rt -lm

.PHONY: all lib engine bench test asm clean

all: lib engine

$(BUILD):
	mkdir -p $(BUILD)

$(MERGED_BC): $(KERNEL_SRCS) | $(BUILD)
	$(LLVM_LINK) $(KERNEL_SRCS) -o $@

$(OPT_BC): $(MERGED_BC)
	$(OPT) -O3 -mcpu=native $< -o $@

$(KERNEL_OBJ): $(OPT_BC)
	$(CC) -O3 -march=native -fPIC -c $< -o $@

$(KERNEL_LIB): $(KERNEL_OBJ)
	ar rcs $@ $<

$(KERNEL_SO): $(KERNEL_OBJ)
	$(CC) -shared -pthread $< -o $@

lib: $(KERNEL_LIB) $(KERNEL_SO)

$(BUILD)/qwen35: $(ENGINE_SRCS) $(KERNEL_LIB)
	$(CC) $(CFLAGS) $(ENGINE_SRCS) $(KERNEL_LIB) -lm -o $@

engine: $(BUILD)/qwen35

$(BUILD)/bench_gemm: bench/bench_gemm.c $(KERNEL_LIB)
	$(CC) $(CFLAGS) $< $(KERNEL_LIB) $(MKL_FLAGS) -o $@

$(BUILD)/bench_gemv: bench/bench_gemv.c $(KERNEL_LIB)
	$(CC) $(CFLAGS) $< $(KERNEL_LIB) $(MKL_FLAGS) -o $@

bench: $(BUILD)/bench_gemm $(BUILD)/bench_gemv

asm: $(OPT_BC)
	$(CC) -O3 -march=native -fPIC -S $< -o $(BUILD)/kernels.s

test: $(KERNEL_SO)
	.venv/bin/python tests/test_prefill.py

clean:
	rm -rf $(BUILD)