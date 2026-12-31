module matrix(input logic clk,rst_n,wr_en,wr_slot,slot,go,
 input logic [3:0] row, input logic [127:0] wdata,planes,
 input logic [2:0] idx,
 output logic [3839:0] sums,
 output logic [11:0] accept,valid,wa,rej,active);
 for(genvar p=0;p<4;p++) begin : speed
    localparam int B=1<<p;
    for(genvar s=0;s<3;s++) begin : storage
        localparam int I=p*3+s;
        localparam string KIND=(s==0)?"lutram":(s==1)?"ff":"latch";
        cim_tile #(.DEPTH(2),.BPC(B),.STORAGE(KIND)) dut(
          .clk,.rst_n,.wr_en,.wr_slot,.slot,.row,.wdata,
          .a_bits(planes[0+:16*B]),.bit_idx(idx),
          .group_valid(go && (int'(idx)%B==0)),
          .psum_q(sums[320*I+:320]),.psum_valid(valid[I]),.busy(active[I]),
          .wr_accept(wa[I]),.wr_reject(rej[I]),.group_accept(accept[I]));
    end
 end
endmodule
