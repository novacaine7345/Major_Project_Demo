// =============================================================================
// Module: fc1_engine
// Description: Fully Connected Layer 1 (FC1) Engine.
//              Input:  256 signed INT8 values from ram_sp_flatten
//              Weights: 32 neurons x 256 inputs = 8192 weights from rom_fc1
//              Biases: 32 signed INT32 biases from rom_bias_fc1
//              Output: 32 signed INT8 values written to internal buffer/ram_fc1
//              Requantization: acc_shifted = (acc + 256) >>> 9
//              Activation: ReLU + Saturation to [0, 127]
// =============================================================================
`timescale 1ns / 1ps

module fc1_engine (
    input  logic        clk,
    input  logic        rst_n,
    
    // Handshake
    input  logic        start,
    output logic        busy,
    output logic        done,
    
    // Interface to Flatten RAM (ram_sp_flatten)
    output logic [7:0]  flat_rd_addr,   // 0 to 255
    input  logic signed [7:0] flat_rd_data,
    
    // Interface to FC1 Weight ROM (rom_fc1)
    output logic [12:0] weight_rd_addr, // 0 to 8191
    input  logic signed [7:0] weight_rd_data,
    
    // Interface to FC1 Bias ROM (rom_bias_fc1)
    output logic [4:0]  bias_rd_addr,   // 0 to 31
    input  logic signed [31:0] bias_rd_data,
    
    // Interface to FC1 Output Buffer (32 signed INT8 values)
    output logic [4:0]  fc1_wr_addr,    // 0 to 31
    output logic signed [7:0] fc1_wr_data,
    output logic        fc1_wr_en
);

    localparam int SHIFT_FC1 = 9;
    localparam int ROUND_OFFSET = 1 << (SHIFT_FC1 - 1); // 256

    typedef enum logic [2:0] {
        IDLE,
        FETCH_BIAS_1,
        FETCH_BIAS_2,
        COMPUTE_NEURON,
        WRITE_NEURON,
        FINISH
    } state_t;

    state_t state;

    logic [4:0] n_cnt;  // Neuron index: 0 to 31
    logic [8:0] in_cnt; // Input step: 0 to 256 (needs 9 bits to hold 256 without overflow)

    logic signed [31:0] current_bias;
    logic signed [31:0] accumulator;

    logic signed [15:0] mult_product;
    assign mult_product = flat_rd_data * weight_rd_data;

    logic signed [31:0] acc_shifted;
    assign acc_shifted = (accumulator + ROUND_OFFSET) >>> SHIFT_FC1;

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
            n_cnt <= 5'd0;
            in_cnt <= 9'd0;
            flat_rd_addr <= 8'd0;
            weight_rd_addr <= 13'd0;
            bias_rd_addr <= 5'd0;
            fc1_wr_addr <= 5'd0;
            fc1_wr_data <= 8'sd0;
            fc1_wr_en <= 1'b0;
            current_bias <= 32'sd0;
            accumulator <= 32'sd0;
        end else begin
            fc1_wr_en <= 1'b0; // Default deassert

            case (state)
                IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        busy <= 1'b1;
                        n_cnt <= 5'd0;
                        bias_rd_addr <= 5'd0;
                        state <= FETCH_BIAS_1;
                    end
                end

                FETCH_BIAS_1: begin
                    state <= FETCH_BIAS_2;
                end

                FETCH_BIAS_2: begin
                    current_bias <= bias_rd_data;
                    accumulator <= bias_rd_data;
                    in_cnt <= 9'd0;
                    state <= COMPUTE_NEURON;
                end

                COMPUTE_NEURON: begin
                    if (in_cnt >= 9'd2) begin
                        accumulator <= accumulator + mult_product;
                    end

                    if (in_cnt == 9'd257) begin
                        state <= WRITE_NEURON;
                    end else begin
                        if (in_cnt < 9'd256) begin
                            flat_rd_addr <= in_cnt[7:0];
                            weight_rd_addr <= (n_cnt * 13'd256) + in_cnt;
                        end
                        in_cnt <= in_cnt + 1'b1;
                    end
                end

                WRITE_NEURON: begin
                    fc1_wr_addr <= n_cnt;
                    fc1_wr_data <= saturated_relu;
                    fc1_wr_en <= 1'b1;

                    if (n_cnt == 5'd31) begin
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
