// =============================================================================
// Module: conv2_engine
// Description: Deterministic, pipelined Conv2 Engine.
//              Input:  8 channels x 12x12 signed INT8 feature map from ram_pool1
//              Kernel: 16 filters x 8 channels x 5x5 weights (3200 weights) from rom_conv2
//              Biases: 16 signed INT32 biases from rom_bias_conv2
//              Output: 16 filters x 8x8 = 1024 signed INT8 values into ram_conv2
//              Requantization: acc_shifted = (acc + 512) >>> 10
//              Activation: ReLU + Saturation to [0, 127]
// =============================================================================
`timescale 1ns / 1ps

module conv2_engine (
    input  logic        clk,
    input  logic        rst_n,
    
    // Handshake
    input  logic        start,
    output logic        busy,
    output logic        done,
    
    // Interface to Pool1 Feature Map RAM (ram_dp_pingpong)
    output logic [10:0] pool1_rd_addr,  // 0 to 1151
    input  logic signed [7:0] pool1_rd_data,
    
    // Interface to Conv2 Weight ROM (rom_conv2)
    output logic [11:0] weight_rd_addr, // 0 to 3199 (depth 4000)
    input  logic signed [7:0] weight_rd_data,
    
    // Interface to Conv2 Bias ROM (rom_bias_conv2)
    output logic [3:0]  bias_rd_addr,   // 0 to 15
    input  logic signed [31:0] bias_rd_data,
    
    // Interface to Conv2 Output RAM (ram_conv2)
    output logic [9:0]  conv2_wr_addr,  // 0 to 1023
    output logic signed [7:0] conv2_wr_data,
    output logic        conv2_wr_en
);

    localparam int SHIFT_CONV2 = 10;
    localparam int ROUND_OFFSET = 1 << (SHIFT_CONV2 - 1); // 512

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
    logic [3:0] f_cnt;  // Output filter: 0 to 15
    logic [2:0] r_cnt;  // Row: 0 to 7
    logic [2:0] c_cnt;  // Col: 0 to 7
    logic [7:0] mac_cnt; // MAC step: 0 to 200

    // Decomposition of mac_cnt (ranges 0 to 199):
    // ch = mac_cnt / 25
    // k = mac_cnt % 25
    // kr = k / 5, kc = k % 5
    logic [2:0] ch_idx;
    logic [4:0] k_in_ch;
    logic [2:0] kr, kc;

    always_comb begin
        if (mac_cnt < 8'd25)       begin ch_idx = 3'd0; k_in_ch = mac_cnt[4:0]; end
        else if (mac_cnt < 8'd50)  begin ch_idx = 3'd1; k_in_ch = mac_cnt - 8'd25; end
        else if (mac_cnt < 8'd75)  begin ch_idx = 3'd2; k_in_ch = mac_cnt - 8'd50; end
        else if (mac_cnt < 8'd100) begin ch_idx = 3'd3; k_in_ch = mac_cnt - 8'd75; end
        else if (mac_cnt < 8'd125) begin ch_idx = 3'd4; k_in_ch = mac_cnt - 8'd100; end
        else if (mac_cnt < 8'd150) begin ch_idx = 3'd5; k_in_ch = mac_cnt - 8'd125; end
        else if (mac_cnt < 8'd175) begin ch_idx = 3'd6; k_in_ch = mac_cnt - 8'd150; end
        else                       begin ch_idx = 3'd7; k_in_ch = mac_cnt - 8'd175; end

        case (k_in_ch)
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

    logic signed [31:0] current_bias;
    logic signed [31:0] accumulator;

    logic signed [15:0] mult_product;
    assign mult_product = pool1_rd_data * weight_rd_data;

    logic signed [31:0] acc_shifted;
    assign acc_shifted = (accumulator + ROUND_OFFSET) >>> SHIFT_CONV2;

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
            f_cnt <= 4'd0;
            r_cnt <= 3'd0;
            c_cnt <= 3'd0;
            mac_cnt <= 8'd0;
            pool1_rd_addr <= 11'd0;
            weight_rd_addr <= 12'd0;
            bias_rd_addr <= 4'd0;
            conv2_wr_addr <= 10'd0;
            conv2_wr_data <= 8'sd0;
            conv2_wr_en <= 1'b0;
            current_bias <= 32'sd0;
            accumulator <= 32'sd0;
        end else begin
            conv2_wr_en <= 1'b0;

            case (state)
                IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        f_cnt <= 4'd0;
                        r_cnt <= 3'd0;
                        c_cnt <= 3'd0;
                        bias_rd_addr <= 4'd0;
                        state <= FETCH_BIAS_1;
                    end
                end

                FETCH_BIAS_1: begin
                    state <= FETCH_BIAS_2;
                end

                FETCH_BIAS_2: begin
                    current_bias <= bias_rd_data;
                    accumulator <= bias_rd_data;
                    mac_cnt <= 8'd0;
                    state <= COMPUTE_PIXEL;
                end

                COMPUTE_PIXEL: begin
                    if (mac_cnt >= 8'd2) begin
                        accumulator <= accumulator + mult_product;
                    end

                    if (mac_cnt == 8'd201) begin
                        state <= WRITE_PIXEL;
                    end else begin
                        if (mac_cnt < 8'd200) begin
                            pool1_rd_addr <= (ch_idx * 11'd144) + ((r_cnt + kr) * 11'd12) + (c_cnt + kc);
                            weight_rd_addr <= (f_cnt * 12'd200) + mac_cnt;
                        end
                        mac_cnt <= mac_cnt + 1'b1;
                    end
                end

                WRITE_PIXEL: begin
                    conv2_wr_addr <= (f_cnt * 10'd64) + (r_cnt * 10'd8) + c_cnt;
                    conv2_wr_data <= saturated_relu;
                    conv2_wr_en <= 1'b1;

                    // Advance pixel coordinates
                    if (c_cnt == 3'd7) begin
                        c_cnt <= 3'd0;
                        if (r_cnt == 3'd7) begin
                            r_cnt <= 3'd0;
                            if (f_cnt == 4'd15) begin
                                state <= FINISH;
                            end else begin
                                f_cnt <= f_cnt + 1'b1;
                                bias_rd_addr <= f_cnt + 1'b1;
                                state <= FETCH_BIAS_1;
                            end
                        end else begin
                            r_cnt <= r_cnt + 1'b1;
                            accumulator <= current_bias;
                            mac_cnt <= 8'd0;
                            state <= COMPUTE_PIXEL;
                        end
                    end else begin
                        c_cnt <= c_cnt + 1'b1;
                        accumulator <= current_bias;
                        mac_cnt <= 8'd0;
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
