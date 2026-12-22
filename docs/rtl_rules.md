# Step 2.5 · Portable RTL rules

Use the same synthesizable core sources for FPGA and ASIC. See
[Step 2.5](runbook.md#step-25--rules-for-target-neutral-rtl-and-the-bpc-addendum),
[decision D25](decisions.md#d25-parallel-bit-planes-and-the-weight-storage-boundary)
and [arithmetic §4.7](arith_spec.md#47-multiple-bit-planes-per-cycle-d25).
These are interface and review requirements for the Stage 3 implementation.

## 1. Target boundary

- Keep `rtl/core/` free of vendor primitives, vendor libraries, `use_dsp` and
  `ram_style` attributes, `initial` blocks, declaration-time state initialization,
  file I/O and hierarchical testbench access. This includes any files included
  into the core. Use portable SystemVerilog for arithmetic and storage inference.
- Put FPGA primitives and attributes in board wrappers or FPGA-specific
  adapters outside the core. Guard any FPGA-only constructs in shared wrappers
  with `` `ifdef FPGA ``. Build with exactly one of `FPGA` and `ASIC` defined.
  Neither define changes arithmetic, table contents or bit order.
- Keep clocks, pin constraints, PLLs, I/O, UART/AXI transport and clock-domain
  crossings outside the core. Use proven synchronizer or asynchronous FIFO
  templates in the front end. Transfer multi-bit data coherently.
- Use one clock `clk`. Sample active-low `rst_n` synchronously on its rising edge.
  Reset control state, valid bits, busy flags, counters and accumulator state.
  Invalidate parameter readiness on reset. Do not rely on power-up RAM contents
  or clear entire memories with a reset loop. Ignore writes under reset.

```systemverilog
always_ff @(posedge clk) begin
    if (!rst_n) begin
        busy_q <= 1'b0;
    end else begin
        busy_q <= busy_d;
    end
end
```

Use nonblocking assignments for clocked state and complete assignments in
`always_comb`. No generated clocks, gated clocks or unintended latches.
Only the explicit latch storage implementation may use level-sensitive
storage with a reviewed enable and timing contract.

## 2. Loading and counting parameters

Both weights and per-channel requantization records enter through write
ports. The simulation TB may use `$readmemh` in its own arrays and drive
the ports. Boards use a host command decoder. Gate-level testbenches drive
the same interface. Never use `$readmemh`, `$readmemb`, force/deposit or
a simulation-only preload inside `rtl/core/`.

1. After reset, load weight rows using slot, row and C signed bytes, then
   load the layer/channel entries for m0, n and bias. See
   [Step 1.5 packing](file_formats.md) for byte order and GAP entries.
2. Accept writes only when idle. Count each accepted row once on its write
   handshake. Count table writes separately. Suppress writes on the start
   edge and through completion. Reject start until all required entries are
   present. Never read an unwritten slot or consume a stale table.
3. Preserve the image between inputs. The preload counter counts accepted
   writes outside inference. Assert that the inference weight-write count
   stays zero. Flag attempted busy writes separately so rejected requests
   cannot silently change state or inflate accepted-write counts.
4. Initial preload, reload and reset followed by reload must all be tested.
   For the frozen 16-column image the reference load is 960 rows and 117
   table entries, including the 32 GAP records.

## 3. Weight storage interface

Route tile weight accesses through `rtl/core/weight_store.sv`. The storage
parameter is an elaboration-time string. Keep the same logical preload,
address, enable, output-valid and compute semantics for every variant.
Use one common contract for the cycle in which a selected slot is consumed.
Document real latency in the adapter and schedule before claiming equivalence.

| STORAGE | Intended target | Implementation contract |
|---|---|---|
| `"lutram"` | FPGA | Infer distributed RAM from portable row banks. Check the mapped resource report. |
| `"ff"` | ASIC or simulation | Standard-cell flip-flops with synchronous write enable and explicit row/slot decode. |
| `"latch"` | ASIC or simulation | Intentional latch banks with one-hot enables, stable data and reviewed setup/hold windows. Verify closure before compute. |
| `"macro"` | ASIC model | Bind the Step 5.3 `sram_cim_array.v` behavioural view through the storage adapter. Verify model ports and timing against the macro views. |

The macro can perform the activation-bit mask internally. Route its gated
outputs directly to the matching plane sum. Apply the mask exactly once.
Do not emulate parallel lanes by hiding extra clocks. Reject unknown storage
names, missing macro views and unsupported storage/BPC pairs during build
or elaboration. Do not use an `initial` block for parameter checks.

## 4. Parameters and numeric contract

| Parameter | Rule |
|---|---|
| `NUM_TILES` | Positive parallel tile count, default 1. |
| `C` | Output columns per tile, 4, 8 or 16. Rows stay fixed at 16. |
| `BPC` | 1, 2, 4 or 8. Default 1. One group takes one compute clock. |
| `n_macs` | Derive `16*C*NUM_TILES*BPC/8`. Reject an inconsistent supplied value. Match the baseline at the same peak rate. |
| `WPORT` | Positive baseline weight bandwidth in bits per cycle. Sweep independently of the compute width. Include the full available bandwidth. |
| `STORAGE` | Select one implementation from §3. Record it with every build. |

For C=16, NUM_TILES=1, BPC=1, peak capacity is 32 int8 MACs/clock.
Peak capacity is not an end-to-end throughput prediction. Keep layer sizes,
padding, strides, slot bases, valid channels and loop bounds in a layer
table. Derive address and counter widths from bounds, with at least one
bit even for a singleton. Avoid unsized shift constants in arithmetic.

Compute b plane sums per column in parallel for BPC=b. Use signed 12-bit
plane sums, at least 20 signed bits through scaling and group reduction,
and signed int32 across chunks. Add bias once. Requantize after the last
chunk with a signed wide intermediate and arithmetic right shift per §3.4
of the arithmetic spec. In SystemVerilog use `$signed(r) >>> n`.
Only the external requantization datapath may use DSPs in the FPGA CIM
engine. Check array DSP usage in synthesis reports.

## 5. Review and lint gate

Run the following Bash commands from the repository root once the Step 3.1
tile sources exist. The example assumes a self-contained tile with a
`STORAGE` and `BPC` parameter. Supply dependencies in package-first order
in a file list if needed. Repeat for each integrated top with its supported
parameters, and add the macro model explicitly for the macro build.

```bash
set -euo pipefail
shopt -s nullglob
sources=(rtl/core/*.sv)
(( ${#sources[@]} > 0 )) || { echo "Missing core RTL" >&2; exit 1; }

# Inspect every hit, including headers. Comments can also match this scan.
grep -REn --include='*.sv' --include='*.svh' --include='*.v' --include='*.vh' \
  'use_dsp|ram_style|\binitial\b|\$readmem[hb]|\b(RAMB|DSP48|BUFG|IBUF|OBUF|MMCME|PLLE|LUT[1-6]|RAM[0-9])' \
  rtl/core/ || test "$?" = 1

for target in FPGA ASIC; do
    if [[ $target == FPGA ]]; then
        stores=(lutram)
    else
        stores=(ff latch)
    fi
    for store in "${stores[@]}"; do
        for b in 1 2 4 8; do
            verilator --lint-only -Wall --top-module cim_tile "-D$target" \
                "-GBPC=$b" "-GSTORAGE=\"$store\"" "${sources[@]}"
        done
    done
done
```

Use the [Verilator command reference](https://verilator.org/guide/latest/exe_verilator.html)
for parameter quoting. Require clean elaboration and lint under **both**
target defines, in separate runs. Any prohibited construct found by source
review fails the gate. Grep alone cannot recognize every vendor primitive.
Do not suppress warnings globally. Record the tool version, defines,
parameters, file list and exit status. Missing sources or tools leave the
gate pending. Neither lint nor numerical Python tests qualify a netlist.

## 6. ASIC verification ladder · notes for the later redraw

Branch at the RTL simulation rung. Preserve the FPGA path separately.
Draw the ASIC path as **RTL → Genus netlist → post-layout netlist with SDF**.

| Rung | Required evidence and pass criterion |
|---|---|
| RTL simulation | Compare the stated Step 1.5 vectors against the integer reference. Check plane sums, group boundaries, signed arithmetic, intermediate outputs, logits, class and scheduled cycles. Require bit-exact agreement. |
| Genus synthesis | Run Conformal logical equivalence checking (LEC) against the matching RTL for each configuration. Require equivalence and review all unmapped or unproven points. Also run gate-level simulation (GLS) using cell models and the same preload protocol. Require bit-exact results on the stated vectors, including the full tile testbench for Step 5.4. |
| Post-layout | Annotate the matching netlist with Standard Delay Format (SDF) at the declared corner. Check annotation coverage and timing violations. Step 5.5 requires both engines on the same 20 clips, bit-exact logits and classes against `ref_int.py` and cycle counts matching RTL. Repeat the appropriate tile tests for the macro flow. |

Archive vector IDs, build configuration, netlist and library versions, timing
corner, logs and the first mismatch. Unknown outputs or missing annotation
cannot establish a pass. The drawing and ASIC sign-offs remain future work.
