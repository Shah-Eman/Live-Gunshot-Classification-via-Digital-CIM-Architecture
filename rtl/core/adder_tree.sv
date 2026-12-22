module adder_tree #(
    parameter int N=16, W=8, parameter bit PIPE=0
)(
    input logic clk, rst_n,
    input logic [N*W-1:0] x,
    output logic signed [W+$clog2(N)-1:0] y
);
    // Binary heap. Each internal level adds one signed bit.
    localparam int S=W+$clog2(N);
    if (N<2 || (N & (N-1))!=0) begin : g_invalid
        require_power_of_two_N_ge_2 invalid();
    end
    for (genvar i=1; i<2*N; i++) begin : node
        localparam int B=S-$clog2(i+1)+1;
        logic signed [B-1:0] v;
        if (i>=N) begin : leaf assign v=$signed(x[(i-N)*W+:W]);
        end else begin : add_pair assign v=node[2*i].v + node[2*i+1].v; end
    end
    // Optional output register. The tile uses the combinational configuration.
    logic signed [S-1:0] pipe_q;
    always_ff @(posedge clk)
        if (!rst_n) pipe_q<='0;
        else pipe_q<=node[1].v;
    assign y=PIPE ? pipe_q : node[1].v;
endmodule
