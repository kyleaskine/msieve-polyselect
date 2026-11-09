# Builds ref_dump against the CADO build the goldens came from (fixtures/reference_env.json).
# Tooling only: the project's own Makefile never builds or runs this.
#
#   make -C tools/reference            build/reference/ref_dump
#   make -C tools/reference dumps      regenerate fixtures/numeric/ (see make_dumps.sh)

CADO       ?= $(HOME)/cado-nfs
CADO_BUILD ?= $(CADO)/build/DESKTOP-3J4UC68
OUT        ?= ../../build/reference

# The same include and library set as msieve-s's cado_murphy (cado_murphy.build.json).
INCLUDES := -I$(CADO) -I$(CADO)/utils -I$(CADO)/polyselect -I$(CADO_BUILD) -I$(CADO)/utils/embedded
LIBS     := $(CADO_BUILD)/polyselect/libpolyselect_common.a $(CADO_BUILD)/utils/libutils.a \
            -lgmp -lm -lpthread

.PHONY: all dumps
all: $(OUT)/ref_dump

$(OUT)/ref_dump: ref_dump.cpp
	@mkdir -p $(OUT)
	g++ -O2 -ffp-contract=off -std=c++20 -fopenmp $(INCLUDES) -o $@ $< $(LIBS)

dumps: $(OUT)/ref_dump
	sh make_dumps.sh $(OUT)/ref_dump
