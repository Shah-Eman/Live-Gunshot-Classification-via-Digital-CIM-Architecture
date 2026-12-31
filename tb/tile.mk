BUILD_ARGS = -j 6
SIM = verilator
TOPLEVEL_LANG = verilog
COCOTB_TOPLEVEL = matrix
COCOTB_TEST_MODULES = test_cim_tile
export PYTHONPATH := $(CURDIR)/tb:$(PYTHONPATH)
VERILOG_SOURCES = $(wildcard $(CURDIR)/rtl/core/*.sv) $(CURDIR)/tb/matrix.sv
COMPILE_ARGS += -DFPGA -j 5
include $(shell cocotb-config --makefiles)/Makefile.sim
