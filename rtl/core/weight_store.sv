module weight_store #(
    parameter int R=16,C=16,WBITS=8,DEPTH=60,
    parameter string STORAGE="lutram",
    localparam int AW=(DEPTH>1)?$clog2(DEPTH):1, D=C*WBITS
)(
    input logic clk,rst_n,we,
    input logic [AW-1:0] wr_slot,slot,
    input logic [$clog2(R)-1:0] row,
    input logic [D-1:0] wdata,
    output logic [R*D-1:0] weights,
    output logic ready
);
    logic [R-1:0] loaded [DEPTH];
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int i=0;i<DEPTH;i++) loaded[i]<='0;
        end else if (we) loaded[wr_slot][row]<=1'b1;
    end
    assign ready=(int'(slot)<DEPTH) && (&loaded[slot]);
    for (genvar r=0;r<R;r++) begin : bank
        logic [D-1:0] mem [DEPTH];
        wire en=we && row==r;
        if (STORAGE=="lutram") begin : ram
            always_ff @(posedge clk)
                if (en) mem[wr_slot]<=wdata;
        end else if (STORAGE=="ff") begin : ff
            for (genvar d=0;d<DEPTH;d++) begin : word
                always_ff @(posedge clk)
                    if (en && wr_slot==d) mem[d]<=wdata;
            end
        end else if (STORAGE=="latch") begin : lat
            for (genvar d=0;d<DEPTH;d++) begin : word
                // Transparent during low phase only. Hold preload stable through rising edge.
                always_latch
                    if (!clk && en && wr_slot==d) mem[d]=wdata;
            end
        end else begin : invalid_storage
            unsupported_storage invalid();
        end
        assign weights[r*D+:D]=mem[slot];
    end
endmodule
