"""Replay the committed WaveDrom examples on the RTL. Run from the repository root."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def bit(signal, pos):
    return int(signal["wave"][:pos+1].rstrip(".")[-1])


def example(path):
    waves = {s["name"]: s for s in json.loads(path.read_text())["signal"] if s}
    data = lambda name: waves[name]["data"]
    bpc = 2 if path.stem == "timing_stall" else int(path.stem[-1])
    assert data("slot")[0].split()[0] == "59"
    lines = ["rst_n=0; group_valid=0; wr_en=0; tick(); rst_n=1; load_slot();"]
    for j, k in enumerate(map(int, data("bit_idx"))):
        valid = bit(waves["group_valid"], j)
        accepted = bit(waves["group_accept"], j)
        bits = data("a_bits (hex)")[j]
        assert len(bits) == bpc * 4
        assert data("planes")[j] == (str(k) if bpc == 1 else f"{k}-{k+bpc-1}")
        tag = f"{path.stem} cycle {j+1}"
        lines.extend([
            f"idx=3'd{k}; a=128'h{bits}; group_valid={valid}; #1;",
            f'assert (accepted{bpc} == {accepted}) else $fatal(1,"{tag} accept");',
            f'assert (int\'($signed(d{bpc}.col[0].delta)) == {data("delta")[j]}) else $fatal(1,"{tag} delta");',
            "tick();",
            f'assert (d{bpc}.next_q == {data("next_q")[j+1]}) else $fatal(1,"{tag} next");',
            f'assert (busy{bpc} == {bit(waves["busy"],j+1)}) else $fatal(1,"{tag} busy");',
            f'assert (valid{bpc} == {bit(waves["psum_valid"],j+1)}) else $fatal(1,"{tag} valid");',
            f'assert (int\'($signed(q{bpc}[19:0])) == {data("col 0 t_q")[j+1]}) else $fatal(1,"{tag} sum");',
        ])
    lines.append(f'group_valid=0; tick(); assert(!valid{bpc}); $display("PASS {path.name}");')
    return "\n".join(lines)


def main():
    src = """
module replay;
 bit clk, rst_n, group_valid, wr_en;
 bit [3:0] row;
 bit [2:0] idx;
 bit [127:0] a, wdata;
 task automatic tick;
    #2; clk=1; #2; clk=0; #1;
 endtask
 task automatic load_slot;
    wr_en=1;
    for (int r=0;r<16;r++) begin
        row=4'(r);
        case(r)
          0: wdata={16{8'd3}};
          1: wdata={16{8'hfe}};
          2: wdata={16{8'd5}};
          3: wdata={16{8'hff}};
          default: wdata='0;
        endcase
        tick();
    end
    wr_en=0;
 endtask
"""
    for b in [1, 2, 4, 8]:
        src += f"""
 wire [319:0] q{b};
 wire busy{b}, valid{b}, accepted{b}, wa{b}, wr{b};
 cim_tile #(.BPC({b})) d{b}(.clk,.rst_n,.group_valid,.wr_en,.row,.wdata,
    .slot(6'd59),.wr_slot(6'd59),.a_bits(a[{16*b-1}:0]),.bit_idx(idx),
    .busy(busy{b}),.psum_valid(valid{b}),.group_accept(accepted{b}),
    .wr_accept(wa{b}),.wr_reject(wr{b}),.psum_q(q{b}));
"""
    src += "initial begin\n"
    for case in ["bpc1", "bpc2", "bpc4", "bpc8", "stall"]:
        src += example(Path(f"docs/diagrams/timing_{case}.json")) + "\n"
    src += "$finish; end\nendmodule\n"
    with TemporaryDirectory() as temp:
        sv = Path(temp) / "replay.sv"
        sv.write_text(src)
        subprocess.run(["verilator", "--binary", "--assert", "--timing", "-DFPGA",
                        "--top-module", "replay", "-CFLAGS", "-std=c++20", "-j", "4",
                        "--Mdir", temp, *sorted(Path("rtl/core").glob("*.sv")), sv],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run([Path(temp) / "Vreplay"], check=True)


if __name__ == "__main__":
    main()
