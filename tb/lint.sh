#!/usr/bin/env bash
set -eu
verilator --version
for target in FPGA ASIC; do
 for storage in lutram ff latch; do
  for b in 1 2 4 8; do
   echo "$target STORAGE=$storage BPC=$b DEPTH=60"
   verilator --lint-only -Wall -D"$target" --top-module cim_tile "-GSTORAGE=\"$storage\"" -GBPC="$b" rtl/core/*.sv
  done
 done
done
echo 'PASS 24/24'
