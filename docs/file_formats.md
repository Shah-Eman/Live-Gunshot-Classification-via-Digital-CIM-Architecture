# Step 1.5 testbench files, version 1

Run `make emit_quick` from the repository root with NumPy installed. This reads
`sw/quant/model_int.npz` and writes `build/vectors/quick/`. The generated files
are local build products. Run `make test_vectors` for the independent reader
and round-trip tests. The quick model has provisional scales. Its purpose here
is bit-exact hardware verification.

```sh
make emit_quick VECTOR_MODEL=other/model_int.npz VECTOR_OUT=build/vectors/other
make emit_quick VECTOR_WINDOWS=windows.npy
python3 sw/vectors/emit.py --model other/model_int.npz --out build/vectors/check --tiles 100 --seed 7
```

Any Step 1.3 archive accepted by `ref_int.load_model_int` with the specified
class order and 8,000-sample topology can supply the parameters. The Make target
uses `$(CALIB)` if present (default `sw/quant/calib_windows.npy`). Set
`VECTOR_WINDOWS=` to omit windows. The Python CLI reads windows only when
`--windows` is supplied. Use a separate output directory for each model.

## Reading a word

Each line is one fixed-width, zero-padded lowercase ASCII hex word followed by LF.
No header, separators, address markers or 0x prefix. Address 0 is the first line.
Bytes within each word are big-endian (leftmost byte most significant), with bit
7 at the left of each byte. Signed fields use two's complement. The tile processes
activation bits 0 through 7 in that order and subtracts the bit-7 contribution.
Array elements are stored in increasing index order, first element on the left.
Cast each signed slice explicitly in SystemVerilog.

Use `$readmemh` in the **testbench only**. Drive the design's load interface from
the testbench. Keep memory file access out of `rtl/core`. Example for conv1:

```systemverilog
logic [127:0] row_mem [0:63];
logic [39:0] expected [0:N_INPUTS*993*16-1];
initial begin
  $readmemh("build/vectors/quick/weights_conv1.mem", row_mem);
  $readmemh("build/vectors/quick/expected_conv1.hex", expected);
end
// Column c is $signed(row_mem[addr][127-8*c -: 8]).
// Compare $signed(expected[i][39:8]) before $signed(expected[i][7:0]).
```

## Tile and parameter images

- **tile_rand.hex** has one 336-byte line per test. Bytes 0–255 are signed int8
  W in row-major order (offset 16*r+c), 256–271 are signed int8 activations
  in row order and 272–335 hold 16 signed int32 results in column order.
  Result c is the raw sum over r of W[r,c] times a[r], without bias. The shared
  `tile_cases.edge_batch()` comes first, then 10,000 seeded random cases by
  default. Results come from `tile_model.bitserial_dot`.
- **weights_NAME.mem** has one 128-bit row per line. Each slot holds 16 rows.
  Until the mapping spec freezes the layout, each output group of 16 channels
  gets one slot per 16-row input chunk. For output channel o and flattened input
  j, slot = (o // 16) * ceil(K / 16) + j // 16. Address = 16 * slot + j % 16.
  Column = o % 16. For convolution j = tap * Cin + input_channel. Dense uses j
  directly. Zero-fill unused rows and columns, including dense columns 5–15.
- **requant_NAME.mem** has one 56-bit word per valid output channel. Bits
  [55:40] hold positive int16 M0, [39:32] unsigned n and [31:0] signed int32
  bias. Add bias once after summing every chunk. GAP has no weights. Its 32
  entries repeat the same multiplier and shift with zero bias. Pooling needs
  neither weights nor requantization.

| NAME | K | Valid outputs | Slots | Weight lines |
|---|---:|---:|---:|---:|
| conv1 | 64 | 16 | 4 | 64 |
| conv2 | 144 | 32 | 18 | 288 |
| conv3 | 288 | 32 | 36 | 576 |
| dense | 32 | 5 | 2 | 32 |

## Network inputs and expected outputs

**inputs.hex** has one signed byte per line. Input i begins at address 8000*i.
Inputs 0–3 are constant −128, constant +127, zero, then a single +127 spike
at sample 4000 with all other samples zero. Inputs 4–7 are uniform random
integers in inclusive ranges [−4,4], [−16,16], [−64,64], [−128,127].
Optional windows follow in file order. Supply a NumPy .npy of shape (N,8000)
or (N,8000,1). Int8 passes through unchanged. Finite floats in [−1,1] use
`ref_int.quantize_input` with the archive's input scale. The default limit is
four windows. Use `--limit N` to change it. No audio is required.

For each input, `ref_int.trace` produces these files. Flatten in input,
position, channel order (channel fastest). For shape L × C, the address is
(i*L + position)*C + channel. GAP and dense have one position.

| File | Shape per input | Bits per line | Contents, most significant first |
|---|---|---:|---|
| expected_conv1.hex | 993 × 16 | 40 | acc1, a1 |
| expected_l1.hex | 993 × 16 | 40 | identical copy of expected_conv1.hex |
| expected_pool1.hex | 248 × 16 | 8 | p1 |
| expected_conv2.hex | 248 × 32 | 40 | acc2, a2 |
| expected_pool2.hex | 62 × 32 | 8 | p2 |
| expected_conv3.hex | 62 × 32 | 40 | acc3, a3 |
| expected_gap.hex | 1 × 32 | 40 | gsum, g |
| expected_dense.hex | 1 × 5 | 40 | acc_dense, z |
| expected_logits.hex | 1 record | 48 | z[0] through z[4], class |

In 40-bit records, [39:8] is the signed int32 accumulator including bias
(or the unscaled GAP sum) and [7:0] is the signed int8 output. Compare both
fields per arithmetic spec §4.6. Saturation can hide accumulator errors.
Pooling is a maximum with no accumulator. Conv1 position 992 is included
even though pool1 drops it.

In the logits record bits [47:40] hold z[0], continuing down to [15:8] for
z[4]. Bits [7:0] hold the unsigned argmax class, lowest index on ties.
Class order is 0 = pistol_9mm, 1 = revolver_38spl, 2 = rifle_556_223,
3 = shotgun_12ga, 4 = background.

**manifest.json** records the format version, seed, directed and random tile
counts, total inputs, appended window count, classes and calibration source.
See the `read` helper in `sw/vectors/test_emit.py` for a NumPy reader.
