// =============================================================================
// Module: pool1_engine
// Description: Deterministic 2x2 Max Pooling Engine for Pool1 layer.
//              Input:  24x24x8 = 4608 signed INT8 values from ram_conv1
//              Stride: 2 (Non-overlapping 2x2 pooling)
//              Output: 12x12x8 = 1152 signed INT8 values into ram_pool1
// =============================================================================
`timescale 1ns / 1ps

module pool1_engine (
    input  logic        clk,
    input  logic        rst_n,
    
    // Handshake
    input  logic        start,
    output logic        busy,
    output logic        done,
    
    // Interface to Conv1 Feature Map RAM (ram_conv1)
    output logic [12:0] conv1_rd_addr, // 0 to 4607
    input  logic signed [7:0] conv1_rd_data,
    
    // Interface to Pool1 RAM (ram_dp_pingpong)
    output logic [10:0] pool1_wr_addr, // 0 to 1151
    output logic signed [7:0] pool1_wr_data,
    output logic        pool1_wr_en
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

    logic [2:0] f_cnt;  // Filter: 0 to 7
    logic [3:0] pr_cnt; // Pool row: 0 to 11
    logic [3:0] pc_cnt; // Pool col: 0 to 11

    logic signed [7:0] max_val;
    logic [12:0] base_filter_addr;
    logic [4:0] in_r0, in_r1;
    logic [4:0] in_c0, in_c1;

    assign base_filter_addr = f_cnt * 13'd576;
    assign in_r0 = {pr_cnt, 1'b0};     // pr * 2
    assign in_r1 = {pr_cnt, 1'b0} + 1; // pr * 2 + 1
    assign in_c0 = {pc_cnt, 1'b0};     // pc * 2
    assign in_c1 = {pc_cnt, 1'b0} + 1; // pc * 2 + 1

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            f_cnt <= 3'd0;
            pr_cnt <= 4'd0;
            pc_cnt <= 4'd0;
            conv1_rd_addr <= 13'd0;
            pool1_wr_addr <= 11'd0;
            pool1_wr_data <= 8'sd0;
            pool1_wr_en <= 1'b0;
            max_val <= 8'sh80;
        end else begin
            pool1_wr_en <= 1'b0; // Default deassert

            case (state)
                IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        f_cnt <= 3'd0;
                        pr_cnt <= 4'd0;
                        pc_cnt <= 4'd0;
                        // Request (r0, c0) of filter 0
                        conv1_rd_addr <= 13'd0;
                        state <= READ_P0;
                    end
                end

                READ_P0: begin
                    // Request (r0, c1)
                    conv1_rd_addr <= base_filter_addr + (in_r0 * 13'd24) + in_c1;
                    state <= READ_P1;
                end

                READ_P1: begin
                    // conv1_rd_data has (r0, c0)
                    max_val <= conv1_rd_data;
                    // Request (r1, c0)
                    conv1_rd_addr <= base_filter_addr + (in_r1 * 13'd24) + in_c0;
                    state <= READ_P2;
                end

                READ_P2: begin
                    // conv1_rd_data has (r0, c1)
                    if (conv1_rd_data > max_val)
                        max_val <= conv1_rd_data;
                    // Request (r1, c1)
                    conv1_rd_addr <= base_filter_addr + (in_r1 * 13'd24) + in_c1;
                    state <= READ_P3;
                end

                READ_P3: begin
                    // conv1_rd_data has (r1, c0)
                    if (conv1_rd_data > max_val)
                        max_val <= conv1_rd_data;
                    state <= WRITE_POOL;
                end

                WRITE_POOL: begin
                    // conv1_rd_data has (r1, c1)
                    logic signed [7:0] final_max;
                    final_max = (conv1_rd_data > max_val) ? conv1_rd_data : max_val;
                    
                    pool1_wr_addr <= (f_cnt * 11'd144) + (pr_cnt * 11'd12) + pc_cnt;
                    pool1_wr_data <= final_max;
                    pool1_wr_en <= 1'b1;

                    // Advance coordinates
                    if (pc_cnt == 4'd11) begin
                        pc_cnt <= 4'd0;
                        if (pr_cnt == 4'd11) begin
                            pr_cnt <= 4'd0;
                            if (f_cnt == 3'd7) begin
                                state <= FINISH;
                            end else begin
                                f_cnt <= f_cnt + 1'b1;
                                conv1_rd_addr <= (f_cnt + 1'b1) * 13'd576; // Start of next filter
                                state <= READ_P0;
                            end
                        end else begin
                            pr_cnt <= pr_cnt + 1'b1;
                            conv1_rd_addr <= base_filter_addr + ((pr_cnt + 4'd1) * 2 * 13'd24) + 13'd0;
                            state <= READ_P0;
                        end
                    end else begin
                        pc_cnt <= pc_cnt + 1'b1;
                        conv1_rd_addr <= base_filter_addr + (in_r0 * 13'd24) + (in_c0 + 5'd2);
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
