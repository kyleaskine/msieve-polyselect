# msieve-polyselect: standalone GPU polynomial selection for GNFS, degree 5.
#
#   make                     build/polyselect
#   make test                host-only tests (no GPU, no Python)
#   make test-gpu            GPU tests; refuses to run while the GPU is busy (FORCE_GPU=1 overrides)
#   make check-standalone    source scan: no CADO, msieve-s, home paths or Python on the build path
#   make check-fixtures      verify fixtures/large against fixtures/large/MANIFEST
#   make gate-scores         M1 gate: reproduce the C188/C194 scores/*.tsv byte for byte (needs
#                            fixtures/large; ROWS=N checks the first N rows of each step)
#   make gate-sopt           M2 gate: size optimization against the reference (needs fixtures/large;
#                            STEPS="c146 resopt e0", E0_ROWS=N, 0 = all 1.56M; SOPT_PATH=gpu runs
#                            the GPU path, refusing while the GPU is busy)
#   make gate-ropt           M3 gate: root optimization against the reference (needs fixtures/large;
#                            STEPS="replay breadth depth murphy", RUNS="c188 c194", SEEDS=N per step;
#                            on the GPU, refusing while it is busy; ROPT_PATH=cpu for the CPU)
#   make test-crash          crash tests on the CPU, killed at every commit point and at fixed times,
#                            resumed, compared (a few minutes each): M4's small import and ropt run,
#                            M5's small stage 1 run (hits.log, the target stop, Ctrl-C), and M6's
#                            polyselect run (the e0 stream, rank; against stage1, import and ropt)
#   make gate-driver         M4 gate: import and ropt of the C188 and C194 inputs on the GPU, results and
#                            every step's outputs against the reference (needs fixtures/large; RUNS="c188")
#   make gate-stage1         M5 gate: GPU stage 1 against the msieve-s goldens in fixtures/stage1, with
#                            MATCH_EMUL=1 to run it on the pre-Volta __match_any_sync emulation,
#                            tiny capacities (every replay path), against the CPU reference on slices
#                            covering the three transform kernels, and on 1 lane (blocking
#                            waits) and 3 (polling) (M7), and special-q above 2^32 (Kleinjung's
#                            exact check on two GPU windows, a CPU-reference window of about 5 min),
#                            and --no-q-bound past the size formula's bound (the same checks on a
#                            window at 10x the bound, about 40 s, and a CPU-reference window, about
#                            80 s), and --q-slices (the golden's C157 window with --aprog 1, whole
#                            against 8 slices: the same hits, about 1 min)
#                            (STEPS="golden caps reference lanes wide nobound slices")
#   make gate-run            M6 gate: polyselect run --stream on a bounded C194 search on the GPU,
#                            against the batch path (stage1, import --policy canonical-v1, ropt) and
#                            the default run (the e0 after stage 1), and killed in stage 1, the e0
#                            stream and breadth (STEPS="stream batch nostream kills")
#   make check-clean-env     build and test a copy with the home directory hidden (msieve-s, CADO and
#                            every other tree there) and Python masked (GPU=1 adds the GPU tests;
#                            GATE=driver also runs gate-driver there, with fixtures/large read-only;
#                            GATE=stage1 runs test-crash and gate-stage1; GATE=run test-crash and
#                            gate-run, the definition of done; GATE="driver stage1 run" all three)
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
# A file-level assignment, so an exported RDC cannot reach every .cu compile: make imports
# the environment as variables, and -rdc=true on stage1_gpu.cu is precisely the 7.3%
# register regression that filter_bloom.cu was split off to avoid. The target-specific
# assignment below still wins for that one file.
RDC :=
# and the flag is named literally in BUILD_ID, not through $(RDC), so the recorded build
# identity does not depend on a variable that is meant to be empty everywhere else
RDC_FILES := src/stage1/filter_bloom.cu
REQ_CXXFLAGS  := -std=c++17 -ffp-contract=off -fno-fast-math -fopenmp -Wall -Wextra \
                 -Isrc -I$(BUILD) -MMD -MP
# MATCH_EMUL=1 takes stage 1's pre-Volta __match_any_sync emulation (s1_match_any in
# src/stage1/stage1_gpu.cu) on any architecture, so it can be checked against the goldens on
# hardware that also has the intrinsic -- `make gate-stage1 MATCH_EMUL=1`. It lands in
# REQ_NVCCFLAGS and so in BUILD_ID, which is what makes a run directory refuse to resume
# across it rather than mixing the two.
MATCH_EMUL ?=
MATCH_EMUL_FLAG := $(if $(MATCH_EMUL),-DPS_MATCH_EMUL,)
REQ_NVCCFLAGS := -std=c++17 -arch=sm_$(CUDA) -ccbin $(CXX) --fmad=false --ftz=false \
                 --prec-div=true --prec-sqrt=true -Isrc -I$(BUILD) -MMD -MP \
                 $(MATCH_EMUL_FLAG) \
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
# test_sopt and test_ropt again, with the GPU paths (built with -DPS_TEST_GPU)
TEST_GPU_BIN  := $(TEST_CU_BIN) $(BUILD)/tests/test_sopt_gpu $(BUILD)/tests/test_ropt_gpu

.PHONY: all test test-gpu test-crash gate-scores gate-sopt gate-ropt gate-driver gate-stage1 gate-run check-standalone check-fixtures check-clean-env clean FORCE
all: $(BUILD)/polyselect

# ---- build identity --------------------------------------------------------------------
# flags.stamp holds every effective flag and the toolchain (compiler and nvcc versions
# and paths). It changes only when they do, and every object and test depends on it, so
# changing a flag or a toolkit rebuilds everything. source_hash.h hashes the sources
# (path and content), the Makefile and the stamp. `polyselect version` prints the hash,
# and run directories record it.

TOOLCHAIN := $(shell $(CXX) --version 2>/dev/null | head -n 1) / $(shell $(NVCC) --version 2>/dev/null | tail -n 1)
BUILD_ID  := CUDA=$(CUDA) NVCC=$(NVCC) CXX=$(CXX) CXXFLAGS=$(CXXFLAGS) NVCCFLAGS=$(NVCCFLAGS) \
             RDC=-rdc=true:$(RDC_FILES) \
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
	$(NVCC) $(NVCCFLAGS) $(REQ_NVCCFLAGS) $(RDC) -c $< -o $@

# The cooperative filter needs relocatable device code, for cg::this_grid().sync().
# This file only, and deliberately: compiling stage1_gpu.cu with -rdc=true costs it 7.3%
# more registers over its 31 kernels and drops seven of them an occupancy class, one from
# 24 warps to 16, which would give back the transform tuning of 2026-12-19
# (STANDALONE_PLAN.md). nvcc device-links the mixed objects at the final link with no
# extra step, since it is the linker.
$(RDC_FILES:%.cu=$(BUILD)/%.cu.o): RDC := -rdc=true

# The working copy is the live defaults file. A deployment can copy the file
# beside the executable or pass --defaults with its own path.
$(BUILD)/polyselect-defaults.json: | $(BUILD) polyselect-defaults.json
	ln -sfr polyselect-defaults.json $@

$(BUILD)/polyselect: $(OBJ) | $(BUILD)/polyselect-defaults.json
	$(NVCC) -arch=sm_$(CUDA) -ccbin $(CXX) -Xcompiler -fopenmp $^ -o $@ $(LDLIBS)

$(BUILD)/libps_host.a: $(LIB_HOST_OBJ)
	rm -f $@
	ar rcs $@ $^

$(BUILD)/tests/%: tests/%.cpp tests/check.h Makefile $(BUILD)/flags.stamp $(BUILD)/libps_host.a
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(REQ_CXXFLAGS) $(TEST_DEFS) -Itests $< -o $@ $(BUILD)/libps_host.a $(LDLIBS)

# M2 forced fallback: these compile src/sopt/sopt_batch.cpp themselves, with recursion
# caps of 2 and a 2304-bit LLL integer (each forces fallbacks on the C188 sample), and
# with 96-bit coefficients (too narrow to load the C188 raw inputs, about 2^119)
$(BUILD)/tests/test_sopt_caps: TEST_DEFS := -DPS_SOPT_MAX_RECURSION=2 -DPS_VAL0_MAX_DEPTH=2 \
                                            -DPS_SOPT_LP=16 -DPS_SOPT_LL=72
$(BUILD)/tests/test_sopt_narrow: TEST_DEFS := -DPS_SOPT_LP=3
$(BUILD)/tests/test_sopt_narrow: tests/test_sopt_caps.cpp

$(BUILD)/tests/%_gpu.o: tests/%.cpp tests/check.h Makefile $(BUILD)/flags.stamp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(REQ_CXXFLAGS) -DPS_TEST_GPU -Itests -c $< -o $@

$(BUILD)/tests/test_sopt_gpu $(BUILD)/tests/test_ropt_gpu: $(BUILD)/tests/%: $(BUILD)/tests/%.o \
                              $(SRC_CU:%.cu=$(BUILD)/%.cu.o) $(BUILD)/libps_host.a
	$(NVCC) -arch=sm_$(CUDA) -ccbin $(CXX) -Xcompiler -fopenmp $^ -o $@ $(LDLIBS)

$(BUILD)/tests/%: tests/%.cu tests/check.h Makefile $(BUILD)/flags.stamp
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(REQ_NVCCFLAGS) -Itests $< -o $@ $(LDLIBS)

# ---- tests -----------------------------------------------------------------------------

test: $(TEST_HOST_BIN)
	@sh tests/run.sh $(TEST_HOST_BIN)

test-gpu: $(TEST_GPU_BIN) $(BUILD)/polyselect
	@FORCE_GPU=$(FORCE_GPU) sh tests/gpu_free.sh
	@sh tests/run.sh $(TEST_GPU_BIN)

# The clean-environment smoke test (STANDALONE_PLAN.md, M0) is the real check; this
# scan catches regressions early.
check-standalone:
	@sh tests/check_standalone.sh

gate-scores: $(BUILD)/polyselect
	@BIN=$(BUILD)/polyselect sh tests/gate_scores.sh $(or $(ROWS),0)

gate-sopt: $(BUILD)/polyselect $(BUILD)/tests/test_sopt $(if $(filter gpu,$(SOPT_PATH)),$(BUILD)/tests/test_sopt_gpu)
	@BIN=$(BUILD)/polyselect SOPT_PATH=$(SOPT_PATH) sh tests/gate_sopt.sh $(STEPS)

gate-ropt: $(BUILD)/polyselect
	@BIN=$(BUILD)/polyselect RUNS="$(RUNS)" SEEDS=$(SEEDS) ROPT_PATH=$(ROPT_PATH) sh tests/gate_ropt.sh $(STEPS)

test-crash: $(BUILD)/polyselect
	@BIN=$(BUILD)/polyselect sh tests/crash_driver.sh
	@BIN=$(BUILD)/polyselect sh tests/crash_stage1.sh
	@BIN=$(BUILD)/polyselect sh tests/crash_run.sh
	@BIN=$(BUILD)/polyselect sh tests/number_run.sh

gate-driver: $(BUILD)/polyselect
	@BIN=$(BUILD)/polyselect sh tests/gate_driver.sh $(RUNS)

gate-stage1: $(BUILD)/polyselect
	@BIN=$(BUILD)/polyselect sh tests/gate_stage1.sh $(STEPS)

gate-run: $(BUILD)/polyselect
	@BIN=$(BUILD)/polyselect sh tests/gate_run.sh $(STEPS)

check-fixtures:
	@cd fixtures/large && sha256sum --quiet -c MANIFEST && echo "fixtures/large: all files match MANIFEST"

check-clean-env:
	@GPU=$(GPU) GATE="$(GATE)" RUNS="$(RUNS)" sh tests/clean_env.sh

clean:
	rm -rf $(BUILD)

-include $(OBJ:.o=.d) $(TEST_HOST_BIN:=.d) $(TEST_CU_BIN:=.d) $(BUILD)/tests/test_sopt_gpu.d \
         $(BUILD)/tests/test_ropt_gpu.d
