# Step 2.1 · Mapping the frozen 8,000-sample CNN

[Runbook Step 2.1](runbook.md#step-21--mapping-spec-how-every-layer-runs-on-tiles)

**Reference build: 87,084 engine clocks per inference.** One 16 × 16 tile,
one bit-plane per cycle, one pipelined requantizer, resident weights.
This is a design contract for Steps 2.2 and 3.3. It has not been measured
in RTL. Count from the accepted start with input A and parameters already
loaded through the edge registering the class. Exclude microphone capture,
preload, host transfer and idle time. No training result enters this schedule.

[Layer map source](diagrams/layer_mapping.drawio) · [System source](diagrams/system.drawio) · [Timing check](../sw/engine_model/check_schedule.py)

![Layer mapping and storage](diagrams/layer_mapping.svg)

## 1. One output, one accumulator

Use [§4 bit-serial dot product](arith_spec.md#4-bit-serial-dot-product),
[§5 layer types](arith_spec.md#5-layer-types) and the
[network definition](../sw/models/cnn1d.py). Shapes below are positions × channels.
Inputs, weights and stored activations are signed int8. Flatten activations
position first, channel fastest. The controller walks **output group → wave
of positions → chunk → bit group**. A tile owns all chunks of one position
and output group. Tiles never reduce into one another.

| Layer | Input → output | Kernel / stride / left pad | K | H = ceil(K/16) | MACs |
|---|---|---|---:|---:|---:|
| conv1 | 8000×1 → 993×16 | 64 / 8 / 0 | 64 | 4 | 1,016,832 |
| pool1 | 993×16 → 248×16 | max 4 / 4 / 0 | — | — | — |
| conv2 | 248×16 → 248×32 | 9 / 1 / 4 | 144 | 9 | 1,142,784 |
| pool2 | 248×32 → 62×32 | max 4 / 4 / 0 | — | — | — |
| conv3 | 62×32 → 62×32 | 9 / 1 / 4 | 288 | 18 | 571,392 |
| gap | 62×32 → 32 | sum then scale | — | — | — |
| dense | 32 → 5 | one position | 32 | 2 | 160 |
| argmax | 5 → 1 | signed, first maximum | — | — | — |

Total: 15,008 weights, 85 biases, 2,731,168 useful MACs. Compute conv1 position
992 and compare it. Pool1 uses positions 0–991 only.

For T = NUM_TILES, C columns and group g, tile u owns p = wave × T + u
and column d owns c = g × C + d. Mask p ≥ Lout and c ≥ Cout.
Dense uses only tile 0, p = 0. For each valid output:

```text
acc = sign_extend_32(bias[c])
for h = 0 .. H-1:
    for r = 0 .. 15 in parallel:
        j = 16*h + r
        tap, ci = divmod(j, Cin)
        i = stride*p + tap - left_pad
        x[r] = input[i,ci] if 0 <= i < Lin and j < K else 0
        # Dense substitutes G[j] for x[r] on a valid row.
    partial = 0
    for b = 0 .. 7 in increasing order:
        P = sum(W[c,16*h+r] * bit(x[r], b) for r = 0 .. 15)
        partial += (P << b) if b < 7 else -(P << 7)
    acc += sign_extend_32(partial)
compare acc with the trace, then requantize once
```

Use §6 widths and sign-extend before shifts. With BPC = bpc, combine
bpc consecutive terms per cycle including the negative sign for bit 7.
The first chunk selects bias instead of prior acc, so there is no separate
bias cycle. No rounding, truncation or saturation between chunks.
Requantization uses the following signed, wide pseudocode:

```text
r = acc*m0 + (1 << (n-1))
q = r >> n
```

Here `>>` means **arithmetic right shift** (arithmetic spec §3.4).
Fill vacated bits with the sign bit so that `q = floor(r / 2^n)`, even for negative
values. For example, `-3 >> 1` gives −2. In SystemVerilog use
`$signed(r) >>> n` with a sufficiently wide signed intermediate and
rounding constant. SystemVerilog `>>` zero-fills. Clamp q to [0,127]
for conv/GAP or [−128,127] for dense. No softmax. GAP sums all 62 post-ReLU positions
in int32 and incorporates 1/62 in the multiplier per §5.6. Scan logits
0 through 4, updating only on strict greater-than.

## 2. Slot addresses and lifetime

Keep all layers **resident** until a model change. One read-only weight image
feeds all lockstep position tiles at the same slot address. Implement one
local store for T=1. For T>1, fan the same row-bank outputs to each tile's
mask logic. All tiles see identical weights and independent activations.
Do not instantiate T full memories and charge only one to the build.
A private-store ASIC variant must account for each physical copy.

Let G = ceil(Cout/C). A layer takes H × G slots. In network order,
base is the prefix sum of previous slot counts. Slot = base + g × H + h.
Row r, column d stores W[gC+d,16h+r]. Zero unused lanes and suppress
their stores. With C=16, a slot is 16 rows × 128 bits = 256 bytes.

| Layer | Base | Columns 0–15 of output | Columns 16–31 of output | Slots | Row writes |
|---|---:|---|---|---:|---:|
| conv1 | 0 | 0–3 | — | 4 | 64 |
| conv2 | 4 | 4–12 | 13–21 | 18 | 288 |
| conv3 | 22 | 22–39 | 40–57 | 36 | 576 |
| dense | 58 | 58–59, lanes 0–4 only | — | 2 | 32 |
| Total | | | | 60 | 960 |

**Example.** conv2 p=0, c=19, h=4 has g=1, d=3, slot 17.
It uses tap 4, so i=0 and rows 0–15 see pool1[0,0–15]. Earlier
chunks h=0–3 read zero. The accumulator retains the bias and all nine
contributions through slot 21. Conv3 takes two chunks per tap.

The [Step 1.5 files](file_formats.md) use layer-local 16-column slots.
For C=16 add base to the file slot. For C=4 or 8 split each file row into
C-byte slices, discard entirely unused groups and readdress by the formula
above. Loading is through the TB/host interface. Keep `$readmemh` out of
`rtl/core`. One preload beat writes one C-byte row. There are 960 such beats
at C=16, then **zero weight writes per inference**. Streaming every layer
would cost 960 beats per repeated inference. Separately preload 117 × 56-bit
requant entries (85 outputs and 32 GAP entries, GAP bias zero).

## 3. Parallelism and memory budgets

`n_macs = 16 × C × NUM_TILES × BPC / 8` is peak equivalent int8 MACs per
clock. Match it on the baseline. Padding, blank lanes, final waves and
memory bandwidth affect useful throughput. At BPC=1 use these base builds.
The ASIC plane sweep multiplies the peak column by 1, 2, 4 or 8. Treat
these as build configurations, with FPGA place-and-route feasibility to check.

| C | Tiles | Peak MACs/clock | Slots | Predicted clocks, BPC=1 |
|---:|---:|---:|---:|---:|
| 4 | 1 | 8 | 236 | 343,092 |
| 8 | 1 | 16 | 118 | 172,404 |
| 16 | 1 | 32 | 60 | 87,084 |
| 16 | 2 | 64 | 60 | 44,434 |
| 16 | 4 | 128 | 60 | 23,262 |
| 16 | 8 | 256 | 60 | 12,550 |
| 16 | 16 | 512 | 60 | 12,774 |
| 16 | 32 | 1024 | 60 | 12,934 |

**Weight capacity.** The XC7A100T has 1,188 Kibit distributed RAM and 135
RAMB36 blocks ([AMD DS180, table 4](https://docs.amd.com/api/khub/documents/2LByHkO~nSZXcei2D55fTg/content#page=3)).
Use 16 row banks, each 60 × 128, all read together. Preload and inference
are mutually exclusive, allowing [64×1 single-port LUT RAM](https://docs.amd.com/r/en-US/ug474_7Series_CLB/Distributed-RAM-SLICEM-Only).
Depth rounding to 64 costs 2,048 memory LUTs or 131,072 bits of 1,216,512,
**89.23% free**. C=4/8 round to depth 256/128 with proportionally narrower
banks, the same bit budget. Deeper banks also need selection logic.

Store requant data in registers, broadcast by group and stage the next
group's parameters independently of the draining group. Two 16-channel
parameter snapshots need at most 1,792 extra bits. If the 117 table entries
instead use distributed memory, even rounding each entry to a separate
64-bit capacity unit adds 7,488 bits before any port replication. Use
registers for simultaneous bias access in this schedule.

**ASIC bits at C=16.** Useful weights 120,064 plus 352 dummy dense bytes
(2,816 bits) = 122,880 bits. Add 6,552 table bits for **129,432 resident
parameter bits** before macro rounding. A 64-deep image plus table is
137,624 bits. If tiles require private stores, use T × 122,880 + 6,552
unrounded bits, with 960T physical row writes at load. BPC reuses weights.
The two activation banks add 262,144 logical bits. Counters, partial sums,
pipeline state, queues and the board front end are separate.

**Activation banks.** Allocate A and B as 1,024 × 128 bits each (16 KiB).
Use four 1,024 × 36 RAMB36 per bank, using 32 data bits per block and
byte write enables. Split each bank into even and odd 8-byte stripes.
An aligned 16-byte vector reads both stripes at one address. A conv1
window starting at byte 8 mod 16 reads odd at a and even at a+1, then
swaps halves. This gives one vector per clock using independent addresses.
Writes of C=4,8,16 use masks, including the five dense bytes. The two banks
have separate roles until a layer has committed every output.

| Stage | Source | Destination | Live output bytes |
|---|---|---|---:|
| Input | host/window | A | 8,000 |
| conv1 | A | B | 15,888 |
| pool1 | B | A | 3,968 |
| conv2 | A | B | 7,936 |
| pool2 | B | A | 1,984 |
| conv3 | A | B | 1,984 |
| gap | B | A | 32 |
| dense | A | B | 5 |
| argmax | B | class register | 3 bits |

The largest tensor takes 993 of 1,024 words. The **device** margin is
127/135 = **94.07% BRAM free**, distinct from slack inside one bank.
Reserving four more RAMB36 for an 8,192 × 16 audio ring still leaves
123/135 = **91.11% free**. See [AMD UG473, table 1-13](https://docs.amd.com/api/khub/documents/9gZGbqBxtlKXxBfkBt~lAg/content#page=30).
Both engine memory estimates clear the 20% threshold. They do not establish
timing, routing, LUT logic or whole-system utilization.

## 4. Cycle contract

All durations below include the clock edge committing the result. Step
directly to the next layer on the following clock. No inter-layer bubbles
or extra start/done states. If a later RTL pipeline adds latency, revise
this contract and the cycle model together.

For a weighted layer define:

- A = min(T,Lout) scheduled tile lanes (here A=T for convolutions, A=1 for dense).
- W = ceil(Lout/A) waves per output group. Mask inactive lanes in the last wave
  but reserve their slots in the schedule.
- D = 8/BPC bit clocks per chunk. I = max(D,A) clocks per chunk interval.
- P = H × I clocks between completed output groups on a given tile.
- Q = requantizers per tile. V = Cout − (G−1)C valid columns in the final group.
- S = ceil(V/Q) issue clocks for that group's final wave.

**Layer clocks = A + G × W × P + S + 2 + A.**

1. Prime the first chunk with A synchronous source reads, one 16-byte
   vector each clock. A request at edge t is usable during [t+1,t+2).
   A padded tap synthesizes zeros in its reserved time.
2. Every chunk interval runs D bit clocks and prefetches the next chunk
   in the last A clocks into alternate input staging. This includes group
   and wave boundaries. The last read response is available at the next
   interval boundary. Hold the current result through any I−D spare clocks.
   The resident slot is available by combinational lookup, sampled once
   per interval and held through bit reuse. Complete acc at the interval
   boundary, retaining a snapshot for requantization.
3. Requantize valid columns in increasing order. Each unit accepts one
   value per clock with three stages (multiply, round/shift, clamp/pack).
   S issues therefore occupy S+2 clocks through the last packed byte.
   Pack results per tile into alternating banks. Write packed words from
   tiles 0…A−1 serially, one per clock with byte enables. Suppress masked
   writes. Only the final batch's pipeline and A write slots extend the layer.
4. At T>8 and BPC=1 activation delivery sets I. The 16- and 32-tile
   builds cannot beat eight tiles with this read port. Wider memory is a
   future schedule change.

### Reference timing example

Count elapsed edges from 0 at the conv1 start. Prime during [0,1).
Position 0 uses slots 0, 1, 2 and 3 in [1,9), [9,17), [17,25) and
[25,33). At edge 33 the tile snapshots all 16 accumulators and starts
position 1. Position 0 issues channels 0–15 during [33,49), completes
packing at 51 and writes B[0] during [51,52). Position 1 completes
at 65. The final conv1 write commits at edge 31,796.

### Why requantization never blocks the array

For each group g let v = min(C,Cout−gC). Require ceil(v/Q) ≤ P. Choose
the following fixed Q across all layers for a build (a conservative bound):

`Q = max(ceil(C/(4D)), ceil(min(C,5)/(2D)))`.

The shortest convolution has four chunks. Dense has two with at most
five useful columns. Since I ≥ D, the bound covers every group. In the
reference build **Q=1** shares 16 columns. Conv1/2/3 need 16 issue clocks
every 32/72/144 clocks. Dense needs 5 every 16. The last pipeline drain
is already charged. With C=16, BPC 1/2/4/8 uses Q 1/1/2/4 respectively.
One unit would fail at BPC=8 on conv1 (16 issues in four clocks).

A snapshot can be replaced after its last issue. Tag each in-flight result
with its destination bank and lane. A full batch commits at offset S+2
and finishes writing by S+2+A ≤ 2P+2, before the same bank's next first
packed byte at offset 2P+3. Consecutive equal-width batches have P ≥ A
clocks between write starts. The only shrinking group is dense at C=4,
where A=1 and the last group still needs at least one issue. Thus neither
the issue port nor the packed writeback port backpressures compute. GAP
uses a single unit in isolation. These claims assume sufficient parameter
register taps, pipelined II=1 and no external arbitration during inference.

### Reference count for Steps 2.2 and 3.3

| Stage | Schedule | Clocks |
|---|---|---:|
| conv1 | 1 + 993 × 4 × 8 + 16 + 2 + 1 | 31,796 |
| pool1 | 248 × 1 × 4 + 1 | 993 |
| conv2 | 1 + 2 × 248 × 9 × 8 + 16 + 2 + 1 | 35,732 |
| pool2 | 62 × 2 × 4 + 1 | 497 |
| conv3 | 1 + 2 × 62 × 18 × 8 + 16 + 2 + 1 | 17,876 |
| gap | 62 × 2 + 1 + 32 + 2 | 159 |
| dense | 1 + 2 × 8 + 5 + 2 + 1 | 25 |
| argmax | 1 + 5 | 6 |
| **Total** | **85,429 weighted + 1,655 other** | **87,084** |

Pooling uses a separate fixed 16-lane maximum over four successive source
positions. For each output position and 16-channel block read four vectors,
fold each response into a running maximum and write on the fourth response.
Total = 4 × Lout × ceil(Cout/16) + 1 for the last synchronous response.
GAP reads two blocks per position, accumulates 32 sums, waits one final
response, then streams 32 values through one requantizer directly into
byte-enabled destination writes. Argmax reads the five logits in one word
then compares one signed byte per clock. These blocks are independent of C.

## 5. Counter contract

Latch unsigned 64-bit totals at done, including the last active clock.
Clear inference counters on accepted start, count the first prime clock,
and retain a separate preload count. Expose snapshots through the host
interface. Count enabled transactions, including simultaneous events by
population count. A suppressed request or repeated use of a held operand
does not increment a counter.

| Counter | Unit and rule | Reference |
|---|---|---:|
| cycles | active clocks through registered class | 87,084 |
| preload_weight_writes | one C-byte row at model load | 960 |
| weight_writes | same events inside inference, assert zero | 0 |
| weight_reads | one whole resident slot fetched per scheduled chunk for all tiles | 10,670 |
| act_reads | one source vector fetch of 16 bytes, including pool/GAP/argmax | 12,163 |

For weighted layers weight_reads = Σ(G × W × H). The reference terms
are 3,972 + 4,464 + 2,232 + 2. Each fetch addresses 16 physical row
banks. Logical tile consumptions and physical bank reads are different
metrics. Count one activation fetch per active position, group and real
chunk. Conv2 skips 2 × (1+2+3+4) × 2 = 40 padded chunks and conv3 skips
80. Hence 10,670 − 120 + 992 + 496 + 124 + 1 = 12,163. For T>1 count
valid positions individually even when several tiles share a weight read.
Exclude parameter-table accesses, prefetch bubbles, host I/O and the ring.

## 6. Board boundary and review

![System draft](diagrams/system.svg)

The [system drawing](diagrams/system.drawio) follows the [front-end contract](frontend.md)
for this 8,000-sample build. It is a Step 4.8 draft. The microphone stream
crosses an asynchronous FIFO into the engine domain. Every PCM sample
feeds both detector and ring. A trigger marks a pointer. Track overlapping
windows by start address and replace a preempted trigger. Capture 640
samples before and 5,760 starting at the trigger. Apply per-window gain
to those 6,400 samples and append 1,600 zeros. Use the loaded input scale
for quantization. No assumption that the proposed 1/128 scale was adopted.
An 8,192-sample ring leaves 1,792 sample periods to begin extracting the
oldest sample after capture. Queue descriptors and flag overruns. Verify
worst-case host/service timing in Step 4.7. The host can also preload
parameters and inject a test vector independently of the microphone.

### Reproduce the checks

From the repository root, with NumPy installed:

```sh
python3 sw/engine_model/check_schedule.py
make emit_quick VECTOR_WINDOWS=
python3 sw/engine_model/check_replay.py
```

The first command checks predicted timing and port availability across
32 builds. The second regenerates eight quick inputs and expected tensors
from the current integer archive. The third reads those packed files and
recomputes each layer by slot using wide integer dot products. It compares
accumulators, pooled and requantized outputs, logits and class IDs. It
counts logical reads from the address sequence and compares them to §5.
These are calculated counts. No RTL counters or bit-plane partials are
observed. Per-cycle tile verification remains separate.

**Review handoff.** A non-author must still trace slot
17, both chunk halves of a conv3 tap, the last masked wave and every A/B
swap on the editable layer map. Confirm storage and timing after synthesis.


### Reviewer checklist

- [x] Derived the cycle total and checked all 32 schedules for issue and write conflicts.
- [x] Budgeted physical LUTRAM and BRAM against the Nexys 20% free-space requirement.
- [x] Specified resident addressing, mask rules and parameter sharing.
- [ ] Independent team member checks the editable layer drawing against the schedule.
- [ ] Steps 2.2 and 3.3 reproduce the count with the engine model and RTL respectively.
