module slot_test;
    bit clk,rst_n,wr_en,group_valid;
    bit [5:0] wr_slot,slot;
    bit [3:0] row;
    bit [127:0] wdata;
    bit [31:0] a_bits;
    bit [2:0] bit_idx;
    wire wr_accept,wr_reject,group_accept,busy,psum_valid;
    wire [319:0] psum_q;
    wire signed [11:0] pipe_sum;
    adder_tree #(.PIPE(1)) piped(.clk,.rst_n,.x(wdata),.y(pipe_sum));
    cim_tile #(.BPC(2)) tile(.*);
    task automatic tick;
        #2; clk=1; #2; clk=0; #1;
    endtask
    task automatic check_group(input bit [2:0] idx, input bit [31:0] planes,
                               input integer expected, input bit take);
        bit [319:0] prior;
        prior=psum_q;
        bit_idx=idx;
        a_bits=planes;
        #1;
        assert(group_accept==take) else $fatal(1,"Handshake idx %d",idx);
        tick();
        if (take) begin
            assert(psum_q=={16{expected[19:0]}}) else $fatal(1,"Wrong sum");
            assert(psum_valid==(idx==6)) else $fatal(1,"Wrong valid");
            $display("slot=%d idx=%d T=%d valid=%b",slot,idx,$signed(psum_q[19:0]),psum_valid);
        end else begin
            assert(psum_q==prior && !psum_valid) else $fatal(1,"Stall failed");
        end
    endtask
    initial begin
        tick(); rst_n=1;
        wr_en=1; wr_slot=60; #1;
        assert(wr_reject && !wr_accept) else $fatal(1,"Range");
        wr_slot=59; slot=59;
        for(int i=0;i<16;i++) begin
            row=4'(i);
            case (i)
                0:wdata={16{8'd3}};
                1:wdata={16{8'hfe}};
                2:wdata={16{8'd5}};
                3:wdata={16{8'hff}};
                default:wdata=0;
            endcase
            tick();
            assert(pipe_sum==12'($signed(wdata[7:0]))*16) else $fatal(1,"Pipeline");
            if(i==14) begin
                wr_en=0; group_valid=1; check_group(0,0,0,0);
                group_valid=0; wr_en=1;
            end
        end
        wr_en=0; group_valid=1;
        check_group(0,32'h0008_000e,0,1);
        check_group(2,32'h000c_000e,40,1);
        group_valid=0; check_group(4,0,0,0);
        group_valid=1; check_group(6,0,0,0);
        check_group(4,32'h000c_000c,232,1);
        check_group(6,32'h0005_000c,-536,1);
        group_valid=0; tick();
        assert(!psum_valid && !busy) else $fatal(1,"Completion");
        $display("PASS depth 60, BPC 2, LUTRAM, piped tree");
        $finish;
    end
endmodule
