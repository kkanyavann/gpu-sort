# Linux / WSL build. On Windows use build.ps1 instead.
#   make                 build bin/bench for the GPU in this machine
#   make ARCH=sm_89      RTX 40 series   (sm_86: RTX 30, sm_75: T4 / RTX 20)
#   make test            correctness suite for every implemented sort
#   make bench           full benchmark -> results/bench.csv
ARCH ?= native
NVCC ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Iinclude

SRC := src/bench.cu src/registry.cpp \
       src/common/data_gen.cpp src/common/checker.cpp \
       src/cpu/cpu_sorts.cpp \
       $(wildcard src/gpu/*.cu)
HDR := $(wildcard include/*)

all: bin/bench

bin/bench: $(SRC) $(HDR)
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $@

test: bin/bench
	./bin/bench --test

bench: bin/bench
	@mkdir -p results
	./bin/bench --sizes 10:27 --dist all --reps 5 --cpu-reps 3 --out results/bench.csv

clean:
	rm -rf bin

.PHONY: all test bench clean
