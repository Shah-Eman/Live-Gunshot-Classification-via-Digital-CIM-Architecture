module cim_tile #(
    parameter int R=16,C=16,WBITS=8,ABITS=8,DEPTH=60,BPC=1,
    parameter string STORAGE="lutram",
    localparam int AW=(DEPTH>1)?$clog2(DEPTH):1
)(
    input logic clk,rst_n,wr_en,group_valid,
    input logic [AW-1:0] wr_slot,slot,
    input logic [$clog2(R)-1:0] row,
    input logic [C*WBITS-1:0] wdata,
    input logic [R*BPC-1:0] a_bits,
    input logic [2:0] bit_idx,
    output logic wr_accept,wr_reject,group_accept,busy,psum_valid,
    output logic [20*C-1:0] psum_q
);
    if (R!=16 || !(C==4 || C==8 || C==16) || WBITS!=8 || ABITS!=8 ||
        DEPTH<1 || !(BPC==1 || BPC==2 || BPC==4 || BPC==8)) begin : invalid_params
        unsupported_tile_configuration invalid();
    end
    logic [R*C*WBITS-1:0] weights;
    logic ready;
    logic [AW-1:0] slot_q;
    logic [2:0] next_q;
    wire last_group=bit_idx==3'(ABITS-BPC);
    assign group_accept=rst_n && group_valid && ready && bit_idx==next_q &&
                        (!busy || slot==slot_q);
    assign wr_accept=rst_n && wr_en && !busy && !group_valid && int'(wr_slot)<DEPTH;
    assign wr_reject=rst_n && wr_en && !wr_accept;
    weight_store #(.R(R),.C(C),.WBITS(WBITS),.DEPTH(DEPTH),.STORAGE(STORAGE))
        store(.clk,.rst_n,.we(wr_accept),.wr_slot,.slot,.row,.wdata,.weights,.ready);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy<=0;
            psum_valid<=0;
            slot_q<='0;
            next_q<='0;
        end else begin
            psum_valid<=group_accept && last_group;
            if (group_accept) begin
                busy<=!last_group;
                slot_q<=slot;
                next_q<=last_group ? '0 : bit_idx+3'(BPC);
            end
        end
    end
    for (genvar c=0;c<C;c++) begin : col
        logic signed [19:0] term [BPC];
        logic signed [19:0] delta,t_q;
        for (genvar l=0;l<BPC;l++) begin : lane
            logic [R*WBITS-1:0] masked;
            logic signed [11:0] plane;
            wire [2:0] k=bit_idx+3'(l);
            for (genvar r=0;r<R;r++) begin : mask
                assign masked[r*WBITS+:WBITS]=weights[(r*C+c)*WBITS+:WBITS]
                    & {WBITS{a_bits[l*R+r]}};
            end
            adder_tree #(.N(R),.W(WBITS),.PIPE(0)) tree(.clk,.rst_n,.x(masked),.y(plane));
            wire signed [19:0] scaled=20'(plane) <<< k;
            assign term[l]=(k==7) ? -scaled : scaled;
        end
        always_comb begin
            delta='0;
            for (int l=0;l<BPC;l++) delta=delta+term[l];
        end
        always_ff @(posedge clk)
            if (!rst_n) t_q<='0;
            else if (group_accept) t_q<=(bit_idx==0 ? 20'sd0 : t_q)+delta;
        assign psum_q[c*20+:20]=t_q;
    end
endmodule
