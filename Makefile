# msieve-polyselect: standalone GPU polynomial selection for GNFS, degree 5.
#
#   make                     build/polyselect
#   make test                host-only tests (no GPU, no Python)
#   make test-gpu            GPU tests; refuses to run while the GPU is busy (FORCE_GPU=1 overrides)
#   make check-standalone    source scan: no CADO, msieve-s, home paths or Python on the build path
#   make check-fixtures      verify fixtures/large against fixtures/large/MANIFEST
#   make gate-scores         M1 gate: reproduce the C188/C194 scores/*.tsv byte for byte (needs
#                            fixtures/large; ROWS=N checks the first N rows of each step)
#   make check-clean-env     build and test a copy with the home directory hidden (msieve-s, CADO and
#                            every other tree there) and Python masked (GPU=1 adds the GPU tests)
#
# Floating point: host code builds with -ffp-contract=off -fno-fast-math and device code
# with --fmad=false and IEEE division and square root, so nothing is fused unless the
# source says fma(). Ported CADO code must call fma() exactly where CADO's own objects
# fuse: its C files are unfused, while its C++ files (double_poly.cpp, murphyE.cpp, ...)
# are fused wherever g++ chose (CLAUDE.md, "Floating point"). tests/test_fp_* check this.
#
# CXXFLAGS and NVCCFLAGS are for optimization and debugging. The flags this project
# depends on are in REQ_* and come last on every command line, so they win.

CUDA      ?= 120
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
BUILD     ?= build

CXXFLAGS  ?= -O2 -g
NVCCFLAGS ?= -O2
REQ_CXXFLAGS  := -std=c++17 -ffp-contract=off -fno-fast-math -fopenmp -Wall -Wextra \
                 -Isrc -I$(BUILD) -MMD -MP
REQ_NVCCFLAGS := -std=c++17 -arch=sm_$(CUDA) -ccbin $(CXX) --fmad=false --ftz=false \
                 --prec-div=true --prec-sqrt=true -Isrc -I$(BUILD) -MMD -MP \
                 -Xcompiler -fopenmp,-ffp-contract=off,-fno-fast-math,-Wall
LDLIBS    := -lgmp -lm

# ---- sources -------------------------------------------------------------------------

SRC_HOST := $(sort $(shell find src -name '*.cpp'))
SRC_CU   := $(sort $(shell find src -name '*.cu'))
SRC_ALL  := $(sort $(shell find src -type f \( -name '*.cpp' -o -name '*.cu' -o -name '*.h' -o -name '*.cuh' \)))
OBJ      := $(SRC_HOST:%.cpp=$(BUILD)/%.o) $(SRC_CU:%.cu=$(BUILD)/%.cu.o)
# Host-only objects other than main, as a library for the host tests: they test the
# same object code the program links.
LIB_HOST_OBJ := $(filter-out $(BUILD)/src/driver/main.o,$(SRC_HOST:%.cpp=$(BUILD)/%.o))

TEST_HOST := $(sort $(wildcard tests/test_*.cpp))
TEST_CU   := $(sort $(wildcard tests/test_*.cu))
TEST_HOST_BIN := $(TEST_HOST:tests/%.cpp=$(BUILD)/tests/%)
TEST_CU_BIN   := $(TEST_CU:tests/%.cu=$(BUILD)/tests/%)

.PHONY: all test test-gpu gate-scores check-standalone check-fixtures check-clean-env clean FORCE
all: $(BUILD)/polyselect

# ---- build identity --------------------------------------------------------------------
# flags.stamp holds every effective flag and the toolchain (compiler and nvcc versions
# and paths). It changes only when they do, and every object and test depends on it, so
# changing a flag or a toolkit rebuilds everything. source_hash.h hashes the sources
# (path and content), the Makefile and the stamp. `polyselect version` prints the hash,
# and run directories record it.

TOOLCHAIN := $(shell $(CXX) --version 2>/dev/null | head -n 1) / $(shell $(NVCC) --version 2>/dev/null | tail -n 1)
BUILD_ID  := CUDA=$(CUDA) NVCC=$(NVCC) CXX=$(CXX) CXXFLAGS=$(CXXFLAGS) NVCCFLAGS=$(NVCCFLAGS) \
             REQ_CXXFLAGS=$(REQ_CXXFLAGS) REQ_NVCCFLAGS=$(REQ_NVCCFLAGS) LDLIBS=$(LDLIBS) \
             TOOLCHAIN=$(TOOLCHAIN)

$(BUILD)/flags.stamp: FORCE | $(BUILD)
	@printf '%s\n' '$(BUILD_ID)' > $@.tmp; \
	if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv $@.tmp $@; fi

$(BUILD)/source_hash.h: $(SRC_ALL) Makefile $(BUILD)/flags.stamp
	@h=$$(sha256sum $(SRC_ALL) Makefile $(BUILD)/flags.stamp | sha256sum | cut -c1-64); \
	printf '#pragma once\n#define POLYSELECT_SOURCE_SHA256 "%s"\n' "$$h" > $@.tmp; \
	printf '#define POLYSELECT_BUILD_ID "%s"\n' "$$(sed 's/["\\]/\\&/g' $(BUILD)/flags.stamp)" >> $@.tmp; \
	if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv $@.tmp $@; fi

# ---- rules -----------------------------------------------------------------------------
# source_hash.h is order-only for objects: only main.cpp includes it, and its .d file
# carries that dependency, so editing one source doesn't recompile everything.

$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: %.cpp Makefile $(BUILD)/flags.stamp | $(BUILD)/source_hash.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(REQ_CXXFLAGS) -c $< -o $@

$(BUILD)/%.cu.o: %.cu Makefile $(BUILD)/flags.stamp | $(BUILD)/source_hash.h
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(REQ_NVCCFLAGS) -c $< -o $@

$(BUILD)/polyselect: $(OBJ)
	$(NVCC) -arch=sm_$(CUDA) -ccbin $(CXX) -Xcompiler -fopenmp $^ -o $@ $(LDLIBS)

$(BUILD)/libps_host.a: $(LIB_HOST_OBJ)
	rm -f $@
	ar rcs $@ $^

$(BUILD)/tests/%: tests/%.cpp tests/check.h Makefile $(BUILD)/flags.stamp $(BUILD)/libps_host.a
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(REQ_CXXFLAGS) -Itests $< -o $@ $(BUILD)/libps_host.a $(LDLIBS)

$(BUILD)/tests/%: tests/%.cu tests/check.h Makefile $(BUILD)/flags.stamp
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(REQ_NVCCFLAGS) -Itests $< -o $@ $(LDLIBS)

# ---- tests -----------------------------------------------------------------------------

test: $(TEST_HOST_BIN)
	@sh tests/run.sh $(TEST_HOST_BIN)

test-gpu: $(TEST_CU_BIN) $(BUILD)/polyselect
	@FORCE_GPU=$(FORCE_GPU) sh tests/gpu_idle.sh
	@sh tests/run.sh $(TEST_CU_BIN)

# The clean-environment smoke test (STANDALONE_PLAN.md, M0) is the real check; this
# scan catches regressions early.
check-standalone:
	@sh tests/check_standalone.sh

gate-scores: $(BUILD)/polyselect
	@BIN=$(BUILD)/polyselect sh tests/gate_scores.sh $(or $(ROWS),0)

check-fixtures:
	@cd fixtures/large && sha256sum --quiet -c MANIFEST && echo "fixtures/large: all files match MANIFEST"

check-clean-env:
	@GPU=$(GPU) sh tests/clean_env.sh

clean:
	rm -rf $(BUILD)

-include $(OBJ:.o=.d) $(TEST_HOST_BIN:=.d) $(TEST_CU_BIN:=.d)
