# Step 3.1 • CIM tile design review

[Complete PDF](diagrams/CIM_Step_3_1.pdf) · [Editable 15-sheet drawing](diagrams/tile_datapath.drawio) · [Arithmetic §4](arith_spec.md) · [RTL rules](rtl_rules.md) · [Test logs](../results/step31/)

Start with [sheet 03, the CIM tile datapath](diagrams/tile_datapath.svg). Sheet 04 expands the reduction tree, sheet 06 shows the controller and sheet 07 connects them. Dots mark junctions. D and Q label register inputs and outputs. EN is the update enable. SR is the synchronous active-low reset input. The parent supplies a slot, a group index and activation bits. A valid request for the expected group of a loaded slot advances all 16 columns on the same rising edge. An output is one **chunk** of 16 input rows. Combining chunks, adding bias, requantization and layer scheduling belong to the engine.

![Controller and datapath connections](diagrams/tile_combined.svg)

## Sheet index

| Sheet | Drawing | RTL or verification source |
|---|---|---|
|01|[Module hierarchy](diagrams/tile_hierarchy.svg)|Only cim_tile, weight_store and adder_tree are module definitions.|
|02|[Bank selection and byte routing](diagrams/tile_array.svg)|Each bank implements its own row comparison. Shared ports are named at the top.|
|03|[CIM tile datapath](diagrams/tile_datapath.svg)|col[c] and lane[l] are generated scopes.|
|04|[Adder tree](diagrams/column.svg)|The masks precede the module boundary.|
|05|[Local state transitions](diagrams/tile_fsm.svg)|Phase labels describe busy and next_q at BPC = 2. There is no extra DONE clock.|
|06|[Local controller schematic](diagrams/tile_control.svg)|The two feedback paths check slot and expected index. Named signals also connect enables and synchronous reset.|
|07|[Combined tile](diagrams/tile_combined.svg)|The parent supplies a_bits, bit_idx and slot.|
|08|[Lane replication](diagrams/tile_bpc.svg)|BPC is fixed at elaboration.|
|09|[Timing comparison](diagrams/tile_timing.svg)|The first four schedules use one signed vector.|
|10|[Preload and recovery](diagrams/tile_stalls.svg)|[Slot test](../tb/slot_test.sv) edge numbering starts with the reset tick.|
|11–15|[BPC 1](diagrams/trace_bpc1.svg) · [2](diagrams/trace_bpc2.svg) · [4](diagrams/trace_bpc4.svg) · [8](diagrams/trace_bpc8.svg) · [Stall](diagrams/trace_stall.svg)|The full timing sheets use the same five WaveDrom JSON sources as the replay below.|

The drawings describe RTL revision 79237f8. The sheets use R = C = 16, DEPTH = 60 and BPC = 2 unless labeled otherwise. The slot test also instantiates an independent registered tree. It is outside the tile.

## From one write to 16 outputs

A write supplies one 128-bit row at one slot. The same slot address selects all 16 banks for a combinational read. Each column takes a different byte from each row. For example, column 3 takes bytes 3, 19, …, 243. No run-time column-select signal is required. A dot indicates a connection where buses cross.

![All sixteen banks and all sixteen columns](diagrams/tile_array.svg)

## Inside column c

The drawing elaborates BPC = 2. The RTL defaults to BPC = 1. For lane l, the activation bit for row r is a_bits[16l+r]. Each bit gates an entire signed byte. Sign extension must precede shifting. Only absolute index 7 has coefficient −128. The two lane terms feed one update of t_q. The first group substitutes zero for feedback.

![Two-lane signed datapath](diagrams/tile_datapath.svg)

![All masks and pairwise adds in one lane](diagrams/column.svg)

Sixteen products of −128 by −128 reach +262,144. Signed 19 bits stop at +262,143. The 20-bit path covers this boundary. There is no intermediate saturation. Each column uses one accumulator regardless of BPC.

## Control and stalls

![Local admission logic and state elements](diagrams/tile_control.svg)

The tile stores the next expected index. The parent supplies the actual index. The accepted sequence is 0, 2, 4, 6 at BPC = 2. An incorrect index, changed slot during a chunk, missing valid or incomplete slot stalls the state. The accepted final group clears busy while registering psum_valid and the completed result. At BPC = 8, the first group also finishes the chunk. Adjacent completions can keep psum_valid high.

Write requests are blocked while busy or whenever group_valid is asserted. The engine must also prevent writes between chunks during inference. Loaded flags track presence, so an image replacement must finish before the parent launches work. For latch storage, keep the write inputs stable throughout the low clock phase and through the rising edge. Reset clears readiness and control without clearing the array.

## Cycle examples

Column 0 has weights [3, −2, 5, −1] and activations [−128, 5, −3, 127]. The twelve remaining activations are zero. The direct sum is −384 − 10 − 15 − 127 = −536. For the final two planes, P6 = 4 and P7 = 8. Therefore 232 + (4 × 64) − (8 × 128) = −536. Reversing the sign gives +1,512.

The WaveDrom drawings specify expected signals. Read the inputs in a time slot immediately before its **right-hand rising edge**. The next slot shows the updated registers. Hexadecimal activation bits place lane 0 in the low 16 bits. The replay test uses slot 59 with 60 slots and the LUTRAM implementation.

| BPC | Trees across tile | Accepted clocks | Column 0 after each update | Source |
|---:|---:|---:|---|---|
| 1 | 16 | 8 | 2, 0, 8, 40, 104, 232, 488, −536 | [JSON](diagrams/timing_bpc1.json) |
| 2 | 32 | 4 | 0, 40, 232, −536 | [JSON](diagrams/timing_bpc2.json) |
| 4 | 64 | 2 | 40, −536 | [JSON](diagrams/timing_bpc4.json) |
| 8 | 128 | 1 | −536 | [JSON](diagrams/timing_bpc8.json) |

![BPC 1](diagrams/timing_bpc1.svg)
![BPC 2](diagrams/timing_bpc2.svg)
![BPC 4](diagrams/timing_bpc4.svg)
![BPC 8](diagrams/timing_bpc8.svg)

In the [stall example](diagrams/timing_stall.json), the third request is absent. The following index 6 arrives while 4 is expected. Both clocks preserve 40. The next valid 4 and 6 finish the chunk.

![Bubble and rejected request](diagrams/timing_stall.svg)

## RTL consistency review

| Sheet | RTL location | Checked relationship |
|---|---|---|
| 03 | [cim_tile](../rtl/core/cim_tile.sv#L45-L68) | k is 3 bits. P is signed 12. Shift, negation, delta, feedback and t_q are signed 20. Output slices start at 20c. |
| 04 | [adder_tree](../rtl/core/adder_tree.sv#L8-L24) | Heap nodes reduce 16 signed bytes through 8, 4, 2, 1 additions at widths 9, 10, 11, 12. PIPE=0 bypasses pipe_q. Standalone PIPE=1 adds a registered output. |
| 02 | [weight_store](../rtl/core/weight_store.sv#L12-L41) | 16 banks of 60 × 128 bits. Shared 6-bit read address, separate 6-bit write address, 4-bit row select. The 2,048-bit read bus routes fixed column bytes. |
| 05–06 | [control](../rtl/core/cim_tile.sv#L19-L44) | slot_q, next_q, busy and psum_valid widths are 6, 3, 1 and 1. Only psum_valid updates unconditionally outside reset. Ready also requires the slot range check. |
| 07 | [ports](../rtl/core/cim_tile.sv#L1-L14) | wr_accept drives we. ready feeds admission. group_accept enables all accumulators. psum_q is 320 bits and valid is registered. |
| 09–15 | [WaveDrom replay](../tb/check_tile_timing.py) | Inputs drive the RTL. Assertions compare group acceptance and delta before the edge, then next index, busy, valid and column 0 after it. |

The local control drawing expands logic within cim_tile and weight_store. It introduces no separate controller module. The full engine FSM belongs to Step 3.2. This author review leaves the independent human drawing check open. Resource mapping, latch timing, synthesis and physical sign-off remain unverified.

## Reproduction

Use Bash, Python with NumPy and cocotb 2.1, GNU Make, a C++20 compiler and Verilator 5.054. From the repository root run

```bash
mkdir -p build/step31
python3 -c 'from pathlib import Path; from sw.vectors.emit import emit_tiles, SEED; assert emit_tiles(Path("build/step31"), 10000, SEED) == 169'
export TILE_HEX="$PWD/build/step31/tile_rand.hex"
sha256sum "$TILE_HEX"
sha256sum -c results/step31/checksums.txt
bash tb/lint.sh
make -f tb/tile.mk
bash tb/slot_test.sh
python3 tb/check_tile_timing.py
```

Expected vector SHA-256 is `e0e3ff32e25d4451d8f33444aa00a922a44def19cde9cce33dd523744bc6e49d`. The twelve-instance wrapper uses DEPTH=2 to exercise reload and retention efficiently. It issues groups at multiples of BPC within an eight-clock test window. The faster instances finish early. This schedule tests correctness only.

- [Simulation](../results/step31/simulation.log) checks all final columns against the vector file and an int64 dot product. Directed vectors also check intermediate sums. The reset, blocked-write and slot 0 → 1 → 0 challenges precede the sweep.
- [Lint](../results/step31/lint.log) covers FPGA and ASIC defines for every BPC and storage combination at DEPTH=60.
- [Slot test](../results/step31/slot_test.log) checks incomplete preload, address 60 rejection, stalls, slot 59 and a separate PIPE=1 tree.
- [Timing replay](../results/step31/timing.log) checks each waveform against the full-depth design.
- [Negative control](../results/step31/negative_control.log) is an **expected failure**. In a fresh temporary copy of rtl and tb with TILE_HEX still set to its absolute path, replace `? -scaled : scaled` with `? scaled : scaled` in cim_tile.sv. Run the same cocotb command. The first directed vector should fail at speed index 3 (BPC=8), storage index 0. Check for the group mismatch assertion. A build or missing-file error does not count.
