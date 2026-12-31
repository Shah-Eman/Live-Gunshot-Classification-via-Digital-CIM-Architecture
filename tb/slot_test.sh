#!/usr/bin/env bash
set -eu
verilator --binary -CFLAGS -std=c++20 -j 4 -DFPGA --assert --timing --top-module slot_test rtl/core/*.sv tb/slot_test.sv
obj_dir/Vslot_test
