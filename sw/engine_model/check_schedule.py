"""Step 2.1 port and timing check. Pure Python, no model execution or training."""
from math import ceil

# (name, positions, chunks per output, output channels)
LAYERS = (("conv1", 993, 4, 16), ("conv2", 248, 9, 32),
          ("conv3", 62, 18, 32), ("dense", 1, 2, 5))
BUILDS = [(4, 1), (8, 1)] + [(16, 2**i) for i in range(6)]


def schedule(columns, tiles, bpc):
    """Walk all waves and check issue, packing and shared write-port deadlines."""
    bit_clocks = 8 // bpc
    units = max(ceil(columns / (4 * bit_clocks)), ceil(min(columns, 5) / (2 * bit_clocks)))
    cycles = {"pool1": 248 * 4 + 1, "pool2": 62 * 2 * 4 + 1,
              "gap": 62 * 2 + 1 + 32 + 2, "argmax": 1 + 5}
    act_reads = 248 * 4 + 62 * 2 * 4 + 62 * 2 + 1
    slots = weight_reads = 0
    for name, length, chunks, outputs in LAYERS:
        lanes = min(length, tiles)
        period = chunks * max(bit_clocks, lanes)
        groups = ceil(outputs / columns)
        slots += groups * chunks
        clock = lanes
        issue_free = port_free = batch = 0
        bank_free = [0, 0]
        for group in range(groups):
            valid = min(columns, outputs - columns * group)
            for first in range(0, length, lanes):
                for chunk in range(chunks):
                    weight_reads += 1
                    for pos in range(first, min(first + lanes, length)):
                        if name == "conv2" and not 0 <= pos + chunk - 4 < length:
                            continue
                        if name == "conv3" and not 0 <= pos + chunk // 2 - 4 < length:
                            continue
                        act_reads += 1
                    clock += max(bit_clocks, lanes)
                # Half-open time intervals. First packed byte arrives at edge clock+3.
                assert clock >= issue_free, "requantizer still occupied"
                assert bank_free[batch % 2] <= clock + 2, "pack bank still draining"
                issue_free = clock + ceil(valid / units)
                assert port_free <= issue_free + 2, "overlapping activation writes"
                port_free = issue_free + 2 + lanes
                bank_free[batch % 2] = port_free
                batch += 1
        tail = outputs - (groups - 1) * columns
        formula = 2 * lanes + groups * ceil(length / lanes) * period + ceil(tail / units) + 2
        assert port_free == formula, name
        cycles[name] = port_free
    return slots, units, sum(cycles.values()), weight_reads, act_reads


if __name__ == "__main__":
    print("C tiles BPC peak_MACs slots units_per_tile cycles weight_reads act_reads")
    for c, t in BUILDS:
        for b in (1, 2, 4, 8):
            result = schedule(c, t, b)
            if (c, t, b) == (16, 1, 1):
                assert result == (60, 1, 87084, 10670, 12163)
            print(c, t, b, 16 * c * t * b // 8, *result)
