# Makefile for CIM FYP project
# Targets: test_py, tile_demo, model_table, train_quick, calib_windows, quantize,
#          quantize_provisional, verify_model_int, explain_conv1, sim, synth, bit, clean
# Usage:   make test_py                  (Python tests, no tools needed beyond numpy)
#          make tile_demo                (print the spec section 7 worked example)
#          make model_table              (per-layer table of cnn1d.py, checked against spec 5.1)
#          make train_quick MANIFEST=... EDGE_LABELS=...   (Step 1.1 quick model)
#          make calib_windows MANIFEST=... EDGE_LABELS=... (Step 1.3: real calibration windows)
#          make quantize                 (Step 1.3: model_quick.keras -> sw/quant/model_int.npz)
#          make sim
#          make synth TOP=<top_module> BOARD=nexys
#          make bit   TOP=<top_module> BOARD=nexys

BOARD ?= nexys
TOP   ?=

# Board to Vivado part number mapping
ifeq ($(BOARD),nexys)
PART := xc7a100tcsg324-1
else ifeq ($(BOARD),zcu104)
PART := xczu7ev-ffvc1156-2-e
else
$(error Unknown BOARD '$(BOARD)'. Use BOARD=nexys or BOARD=zcu104)
endif

SIMULATOR ?= icarus
PYTHON    ?= python3

RTL_CORE := $(wildcard rtl/core/*.sv) $(wildcard rtl/common/*.sv) $(wildcard rtl/cim/*.sv)
RTL_BOARD := $(wildcard rtl/board/$(BOARD)/*.sv)
RTL := $(RTL_CORE) $(RTL_BOARD)

.PHONY: test_py tile_demo model_table train_quick calib_windows quantize quantize_provisional \
        verify_model_int explain_conv1 sim synth bit clean

# ------------------------------------------------------------------
# Python tests (Step 1.3 integer reference and quantizer, Step 1.4 tile model;
# later steps add their tests here). About one minute in all.
# ------------------------------------------------------------------
test_py:
	$(PYTHON) -m unittest discover -s sw/ref -p 'test_*.py' -v
	$(PYTHON) -m unittest discover -s sw/quant -p 'test_*.py' -v

# Print the arith_spec.md section 7 worked example, cycle by cycle
tile_demo:
	$(PYTHON) sw/ref/tile_model.py

# ------------------------------------------------------------------
# The network (Step 1.1)
# ------------------------------------------------------------------
# Fails if the table printed by cnn1d.py disagrees with arith_spec.md 5.1
model_table:
	$(PYTHON) sw/models/cnn1d.py

MANIFEST    ?= ../Dataset-Final/manifest.csv
EDGE_LABELS ?= ../Dataset/edge-collected-gunshot-audio/gunshot-audio-labels-only.csv

# Quick sanity-check model; never quote its accuracy
train_quick:
	$(PYTHON) sw/models/train_quick.py --manifest "$(MANIFEST)" --edge-labels "$(EDGE_LABELS)"

# ------------------------------------------------------------------
# Quantization and the integer reference (Step 1.3)
# ------------------------------------------------------------------
CALIB ?= sw/quant/calib_windows.npy

# Real calibration windows (needs the dataset and Keras, like train_quick)
calib_windows:
	$(PYTHON) sw/quant/make_calib_windows.py --manifest "$(MANIFEST)" --edge-labels "$(EDGE_LABELS)" --out "$(CALIB)"

# model_quick.keras -> sw/quant/model_int.npz, calibrated on real windows
quantize:
	$(PYTHON) sw/quant/quantize.py --calib "$(CALIB)"

# Same, on synthetic windows: the file is marked PROVISIONAL. Use only until real windows exist.
quantize_provisional:
	$(PYTHON) sw/quant/quantize.py --synthetic-calib 1000

# Re-run the spec's self-checks (m0/n ranges, bias rule 6.3, worst-case acc) on an existing file
verify_model_int:
	$(PYTHON) sw/quant/quantize.py --verify sw/quant/model_int.npz

# Hand-check helper: every product, the sum and the requantization of conv1 output (position 0, channel 0)
explain_conv1:
	$(PYTHON) sw/ref/ref_int.py sw/quant/model_int.npz --explain conv1 0 0

# ------------------------------------------------------------------
# Simulation (cocotb + Icarus Verilog)
# ------------------------------------------------------------------
sim:
	cd tb && \
	SIM=$(SIMULATOR) TOPLEVEL=$(TOP) MODULE=$(TEST_MODULE) make sim

# ------------------------------------------------------------------
# Synthesis only
# ------------------------------------------------------------------
synth:
	cd fpga/tcl && vivado -mode batch -source build.tcl \
	-tclargs $(TOP) $(BOARD) $(PART) -log vivado.log -journal vivado.jou

# ------------------------------------------------------------------
# Full build to bitstream
# ------------------------------------------------------------------
bit:
	cd fpga/tcl && vivado -mode batch -source build.tcl \
	-tclargs $(TOP) $(BOARD) $(PART) -log vivado.log -journal vivado.jou

# ------------------------------------------------------------------
# Clean
# ------------------------------------------------------------------
clean:
	rm -rf fpga/reports/* tb/sim_build/ tb/*.xml tb/*.vcd tb/*.fst
