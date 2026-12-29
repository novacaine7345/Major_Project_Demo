// =============================================================================
// Module: conv1_engine
// Description: Deterministic, pipelined Conv1 Engine.
//              Input:  28x28x1 signed INT8 image from ram_dp_image
//              Kernel: 8 filters of 5x5 signed INT8 weights from rom_conv1
//              Biases: 8 signed INT32 biases from rom_bias_conv1
//              Output: 24x24x8 = 4608 signed INT8 values into ram_conv1
//              Requantization: acc_shifted = (acc + 512) >>> 10
//              Activation: ReLU + Saturation to [0, 127]
// =============================================================================
`timescale 1ns / 1ps

module conv1_engine (
    input  logic        clk,
    input  logic        rst_n,
    
    // Handshake
    input  logic        start,
    output logic        busy,
    output logic        done,
    
    // Interface to Image RAM (Synchronous read, 1 cycle latency)
    output logic [9:0]  img_rd_addr,
    input  logic signed [7:0] img_rd_data,
    
    // Interface to Conv1 Weight ROM (Synchronous read, 1 cycle latency)
    output logic [7:0]  weight_rd_addr, // 0 to 199
    input  logic signed [7:0] weight_rd_data,
    
    // Interface to Conv1 Bias ROM (Synchronous read, 1 cycle latency)
    output logic [2:0]  bias_rd_addr,   // 0 to 7
    input  logic signed [31:0] bias_rd_data,
    
    // Interface to Conv1 Output RAM (ram_conv1)
    output logic [12:0] conv1_wr_addr,  // 0 to 4607
    output logic signed [7:0] conv1_wr_data,
    output logic        conv1_wr_en
);

    localparam int SHIFT_CONV1 = 10;
    localparam int ROUND_OFFSET = 1 << (SHIFT_CONV1 - 1); // 512

    typedef enum logic [2:0] {
        IDLE,
        FETCH_BIAS_1,
        FETCH_BIAS_2,
        COMPUTE_PIXEL,
        WRITE_PIXEL,
        FINISH
    } state_t;

    state_t state;

    // Loop counters
    logic [2:0] f_cnt;  // Filter: 0 to 7
    logic [4:0] r_cnt;  // Row: 0 to 23
    logic [4:0] c_cnt;  // Col: 0 to 23
    logic [5:0] k_cnt;  // Kernel step: 0 to 26

    // Registered bias and accumulator
    logic signed [31:0] current_bias;
    logic signed [31:0] accumulator;
    
    // Kernel index decomposition: k_cnt = kr * 5 + kc
    logic [2:0] kr, kc;
    always_comb begin
        case (k_cnt)
            5'd0:  begin kr = 3'd0; kc = 3'd0; end
            5'd1:  begin kr = 3'd0; kc = 3'd1; end
            5'd2:  begin kr = 3'd0; kc = 3'd2; end
            5'd3:  begin kr = 3'd0; kc = 3'd3; end
            5'd4:  begin kr = 3'd0; kc = 3'd4; end
            5'd5:  begin kr = 3'd1; kc = 3'd0; end
            5'd6:  begin kr = 3'd1; kc = 3'd1; end
            5'd7:  begin kr = 3'd1; kc = 3'd2; end
            5'd8:  begin kr = 3'd1; kc = 3'd3; end
            5'd9:  begin kr = 3'd1; kc = 3'd4; end
            5'd10: begin kr = 3'd2; kc = 3'd0; end
            5'd11: begin kr = 3'd2; kc = 3'd1; end
            5'd12: begin kr = 3'd2; kc = 3'd2; end
            5'd13: begin kr = 3'd2; kc = 3'd3; end
            5'd14: begin kr = 3'd2; kc = 3'd4; end
            5'd15: begin kr = 3'd3; kc = 3'd0; end
            5'd16: begin kr = 3'd3; kc = 3'd1; end
            5'd17: begin kr = 3'd3; kc = 3'd2; end
            5'd18: begin kr = 3'd3; kc = 3'd3; end
            5'd19: begin kr = 3'd3; kc = 3'd4; end
            5'd20: begin kr = 3'd4; kc = 3'd0; end
            5'd21: begin kr = 3'd4; kc = 3'd1; end
            5'd22: begin kr = 3'd4; kc = 3'd2; end
            5'd23: begin kr = 3'd4; kc = 3'd3; end
            default: begin kr = 3'd4; kc = 3'd4; end
        endcase
    end

    // Product of incoming memory words
    logic signed [15:0] mult_product;
    assign mult_product = img_rd_data * weight_rd_data;

    // Shift and Saturation logic for writing pixel
    logic signed [31:0] acc_shifted;
    assign acc_shifted = (accumulator + ROUND_OFFSET) >>> SHIFT_CONV1;

    logic signed [7:0] saturated_relu;
    always_comb begin
        if (acc_shifted < 32'sd0)
            saturated_relu = 8'sd0;
        else if (acc_shifted > 32'sd127)
            saturated_relu = 8'sd127;
        else
            saturated_relu = acc_shifted[7:0];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            f_cnt <= 3'd0;
            r_cnt <= 5'd0;
            c_cnt <= 5'd0;
            k_cnt <= 5'd0;
            img_rd_addr <= 10'd0;
            weight_rd_addr <= 8'd0;
            bias_rd_addr <= 3'd0;
            conv1_wr_addr <= 13'd0;
            conv1_wr_data <= 8'sd0;
            conv1_wr_en <= 1'b0;
            current_bias <= 32'sd0;
            accumulator <= 32'sd0;
        end else begin
            conv1_wr_en <= 1'b0; // Default deassert

            case (state)
                IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        f_cnt <= 3'd0;
                        r_cnt <= 5'd0;
                        c_cnt <= 5'd0;
                        bias_rd_addr <= 3'd0; // Request bias for filter 0
                        state <= FETCH_BIAS_1;
                    end
                end

                FETCH_BIAS_1: begin
                    state <= FETCH_BIAS_2;
                end

                FETCH_BIAS_2: begin
                    // 2 cycles latency from setting bias_rd_addr to bias_rd_data valid
                    current_bias <= bias_rd_data;
                    accumulator <= bias_rd_data; // Initialize accumulator with bias
                    k_cnt <= 6'd0;
                    state <= COMPUTE_PIXEL;
                end

                COMPUTE_PIXEL: begin
                    // At cycle k_cnt, data for (k_cnt - 2) arrives in img_rd_data / weight_rd_data
                    if (k_cnt >= 6'd2) begin
                        accumulator <= accumulator + mult_product;
                    end

                    if (k_cnt == 6'd26) begin
                        // All 25 products have been accumulated. Next cycle: write pixel
                        state <= WRITE_PIXEL;
                    end else begin
                        // Issue next address: for k_cnt (which ranges 0..24)
                        if (k_cnt < 6'd25) begin
                            img_rd_addr <= (r_cnt + kr) * 10'd28 + (c_cnt + kc);
                            weight_rd_addr <= f_cnt * 8'd25 + k_cnt[4:0];
                        end
                        k_cnt <= k_cnt + 1'b1;
                    end
                end

                WRITE_PIXEL: begin
                    // Write the saturated ReLU value to ram_conv1
                    conv1_wr_addr <= (f_cnt * 13'd576) + (r_cnt * 13'd24) + c_cnt;
                    conv1_wr_data <= saturated_relu;
                    conv1_wr_en <= 1'b1;

                    // Advance pixel coordinates (c, r, f)
                    if (c_cnt == 5'd23) begin
                        c_cnt <= 5'd0;
                        if (r_cnt == 5'd23) begin
                            r_cnt <= 5'd0;
                            if (f_cnt == 3'd7) begin
                                // All 8 filters completed!
                                state <= FINISH;
                            end else begin
                                f_cnt <= f_cnt + 1'b1;
                                bias_rd_addr <= f_cnt + 1'b1; // Request next filter's bias
                                state <= FETCH_BIAS_1;
                            end
                        end else begin
                            r_cnt <= r_cnt + 1'b1;
                            accumulator <= current_bias;
                            k_cnt <= 6'd0;
                            state <= COMPUTE_PIXEL;
                        end
                    end else begin
                        c_cnt <= c_cnt + 1'b1;
                        accumulator <= current_bias;
                        k_cnt <= 6'd0;
                        state <= COMPUTE_PIXEL;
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
