// =============================================================================
// Module: fc2_engine
// Description: Fully Connected Layer 2 (FC2) Engine.
//              Input:  32 signed INT8 values from FC1 output buffer
//              Weights: 10 neurons x 32 inputs = 320 weights from rom_fc2
//              Biases: 10 signed INT32 biases from rom_bias_fc2
//              Output: 10 signed INT8 logits registered into logits_out [0:9]
//              Requantization: acc_shifted = (acc + 256) >>> 9
//              Activation: NO ReLU, Signed INT8 Saturation to [-128, 127]
// =============================================================================
`timescale 1ns / 1ps

module fc2_engine (
    input  logic        clk,
    input  logic        rst_n,
    
    // Handshake
    input  logic        start,
    output logic        busy,
    output logic        done,
    
    // Interface to FC1 Buffer (32 signed INT8 values, synchronous read)
    output logic [4:0]  fc1_rd_addr,   // 0 to 31
    input  logic signed [7:0] fc1_rd_data,
    
    // Interface to FC2 Weight ROM (rom_fc2)
    output logic [8:0]  weight_rd_addr, // 0 to 319
    input  logic signed [7:0] weight_rd_data,
    
    // Interface to FC2 Bias ROM (rom_bias_fc2)
    output logic [3:0]  bias_rd_addr,   // 0 to 9
    input  logic signed [31:0] bias_rd_data,
    
    // Final Logit Outputs: 10 signed INT8 values
    output logic signed [7:0] logits_out [0:9]
);

    localparam int SHIFT_FC2 = 9;
    localparam int ROUND_OFFSET = 1 << (SHIFT_FC2 - 1); // 256

    typedef enum logic [2:0] {
        IDLE,
        FETCH_BIAS_1,
        FETCH_BIAS_2,
        COMPUTE_NEURON,
        WRITE_NEURON,
        FINISH
    } state_t;

    state_t state;

    logic [3:0] n_cnt;  // Neuron index: 0 to 9
    logic [5:0] in_cnt; // Input step: 0 to 32

    logic signed [31:0] current_bias;
    logic signed [31:0] accumulator;

    logic signed [15:0] mult_product;
    assign mult_product = fc1_rd_data * weight_rd_data;

    logic signed [31:0] acc_shifted;
    assign acc_shifted = (accumulator + ROUND_OFFSET) >>> SHIFT_FC2;

    logic signed [7:0] saturated_logit;
    always_comb begin
        if (acc_shifted < -32'sd128)
            saturated_logit = 8'sh80;
        else if (acc_shifted > 32'sd127)
            saturated_logit = 8'sd127;
        else
            saturated_logit = acc_shifted[7:0];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            n_cnt <= 4'd0;
            in_cnt <= 6'd0;
            fc1_rd_addr <= 5'd0;
            weight_rd_addr <= 9'd0;
            bias_rd_addr <= 4'd0;
            current_bias <= 32'sd0;
            accumulator <= 32'sd0;
            for (int i = 0; i < 10; i++) logits_out[i] <= 8'sd0;
        end else begin
            case (state)
                IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        n_cnt <= 4'd0;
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
                    in_cnt <= 6'd0;
                    state <= COMPUTE_NEURON;
                end

                COMPUTE_NEURON: begin
                    if (in_cnt >= 6'd2) begin
                        accumulator <= accumulator + mult_product;
                    end

                    if (in_cnt == 6'd33) begin
                        state <= WRITE_NEURON;
                    end else begin
                        if (in_cnt < 6'd32) begin
                            fc1_rd_addr <= in_cnt[4:0];
                            weight_rd_addr <= (n_cnt * 9'd32) + in_cnt;
                        end
                        in_cnt <= in_cnt + 1'b1;
                    end
                end

                WRITE_NEURON: begin
                    logits_out[n_cnt] <= saturated_logit;

                    if (n_cnt == 4'd9) begin
                        state <= FINISH;
                    end else begin
                        n_cnt <= n_cnt + 1'b1;
                        bias_rd_addr <= n_cnt + 1'b1;
                        state <= FETCH_BIAS_1;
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
