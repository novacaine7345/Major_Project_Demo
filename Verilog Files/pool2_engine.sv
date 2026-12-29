// =============================================================================
// Module: pool2_engine
// Description: Deterministic 2x2 Max Pooling and Flatten Engine for Pool2 layer.
//              Input:  16 channels x 8x8 = 1024 signed INT8 values from ram_conv2
//              Stride: 2 (Non-overlapping 2x2 pooling)
//              Output: 16 channels x 4x4 = 256 signed INT8 values written directly
//                      to Flatten RAM (ram_sp_flatten) in CHW order (ch*16 + r*4 + c).
// =============================================================================
`timescale 1ns / 1ps

module pool2_engine (
    input  logic        clk,
    input  logic        rst_n,
    
    // Handshake
    input  logic        start,
    output logic        busy,
    output logic        done,
    
    // Interface to Conv2 Feature Map RAM (ram_conv2)
    output logic [9:0]  conv2_rd_addr, // 0 to 1023
    input  logic signed [7:0] conv2_rd_data,
    
    // Interface to Flatten RAM (ram_sp_flatten)
    output logic [7:0]  flat_wr_addr,  // 0 to 255
    output logic signed [7:0] flat_wr_data,
    output logic        flat_wr_en
);

    typedef enum logic [2:0] {
        IDLE,
        READ_P0,
        READ_P1,
        READ_P2,
        READ_P3,
        WRITE_POOL,
        FINISH
    } state_t;

    state_t state;

    logic [3:0] f_cnt;  // Channel: 0 to 15
    logic [1:0] pr_cnt; // Pool row: 0 to 3
    logic [1:0] pc_cnt; // Pool col: 0 to 3

    logic signed [7:0] max_val;
    logic [9:0] base_filter_addr;
    logic [3:0] in_r0, in_r1;
    logic [3:0] in_c0, in_c1;

    assign base_filter_addr = f_cnt * 10'd64;
    assign in_r0 = {pr_cnt, 1'b0};     // pr * 2
    assign in_r1 = {pr_cnt, 1'b0} + 1; // pr * 2 + 1
    assign in_c0 = {pc_cnt, 1'b0};     // pc * 2
    assign in_c1 = {pc_cnt, 1'b0} + 1; // pc * 2 + 1

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            f_cnt <= 4'd0;
            pr_cnt <= 2'd0;
            pc_cnt <= 2'd0;
            conv2_rd_addr <= 10'd0;
            flat_wr_addr <= 8'd0;
            flat_wr_data <= 8'sd0;
            flat_wr_en <= 1'b0;
            max_val <= 8'sh80;
        end else begin
            flat_wr_en <= 1'b0; // Default deassert

            case (state)
                IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        f_cnt <= 4'd0;
                        pr_cnt <= 2'd0;
                        pc_cnt <= 2'd0;
                        conv2_rd_addr <= 10'd0;
                        state <= READ_P0;
                    end
                end

                READ_P0: begin
                    conv2_rd_addr <= base_filter_addr + (in_r0 * 10'd8) + in_c1;
                    state <= READ_P1;
                end

                READ_P1: begin
                    max_val <= conv2_rd_data;
                    conv2_rd_addr <= base_filter_addr + (in_r1 * 10'd8) + in_c0;
                    state <= READ_P2;
                end

                READ_P2: begin
                    if (conv2_rd_data > max_val)
                        max_val <= conv2_rd_data;
                    conv2_rd_addr <= base_filter_addr + (in_r1 * 10'd8) + in_c1;
                    state <= READ_P3;
                end

                READ_P3: begin
                    if (conv2_rd_data > max_val)
                        max_val <= conv2_rd_data;
                    state <= WRITE_POOL;
                end

                WRITE_POOL: begin
                    logic signed [7:0] final_max;
                    final_max = (conv2_rd_data > max_val) ? conv2_rd_data : max_val;

                    // Address in Flatten RAM: f * 16 + pr * 4 + pc (ranges 0 to 255)
                    flat_wr_addr <= (f_cnt * 8'd16) + (pr_cnt * 8'd4) + pc_cnt;
                    flat_wr_data <= final_max;
                    flat_wr_en <= 1'b1;

                    // Advance coordinates
                    if (pc_cnt == 2'd3) begin
                        pc_cnt <= 2'd0;
                        if (pr_cnt == 2'd3) begin
                            pr_cnt <= 2'd0;
                            if (f_cnt == 4'd15) begin
                                state <= FINISH;
                            end else begin
                                f_cnt <= f_cnt + 1'b1;
                                conv2_rd_addr <= (f_cnt + 1'b1) * 10'd64;
                                state <= READ_P0;
                            end
                        end else begin
                            pr_cnt <= pr_cnt + 1'b1;
                            conv2_rd_addr <= base_filter_addr + ((pr_cnt + 2'd1) * 2 * 10'd8) + 10'd0;
                            state <= READ_P0;
                        end
                    end else begin
                        pc_cnt <= pc_cnt + 1'b1;
                        conv2_rd_addr <= base_filter_addr + (in_r0 * 10'd8) + (in_c0 + 4'd2);
                        state <= READ_P0;
                    end
                end

                FINISH: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    state <= IDLE;
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
