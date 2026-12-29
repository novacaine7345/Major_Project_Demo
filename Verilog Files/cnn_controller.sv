// =============================================================================
// Module: cnn_controller
// Description: Master CNN Sequencer and Orchestrator.
//              Coordinates the layer execution sequence:
//                READY -> CONV1 -> POOL1 -> CONV2 -> POOL2 -> FC1 -> FC2 -> DONE
//              Guarantees persistent DONE status according to the SPI contract.
// =============================================================================
`timescale 1ns / 1ps

module cnn_controller (
    input  logic clk,
    input  logic rst_n,
    
    // Command Interface (from SPI Protocol Handler)
    input  logic cnn_start,
    input  logic cnn_soft_reset,
    output logic cnn_busy,
    output logic cnn_done,
    output logic [7:0] status_code, // 0x00=READY, 0x01=BUSY, 0x02=DONE, 0xFF=ERROR
    
    // Layer 1 Handshakes (Conv1 & Pool1)
    output logic start_conv1,
    input  logic conv1_done,
    output logic start_pool1,
    input  logic pool1_done,
    
    // Layer 2 Handshakes (Conv2 & Pool2)
    output logic start_conv2,
    input  logic conv2_done,
    output logic start_pool2,
    input  logic pool2_done,
    
    // Dense Layer Handshakes (FC1 & FC2)
    output logic start_fc1,
    input  logic fc1_done,
    output logic start_fc2,
    input  logic fc2_done
);

    typedef enum logic [3:0] {
        ST_READY      = 4'd0,
        ST_CONV1      = 4'd1,
        ST_POOL1      = 4'd2,
        ST_CONV2      = 4'd3,
        ST_POOL2      = 4'd4,
        ST_FC1        = 4'd5,
        ST_FC2        = 4'd6,
        ST_DONE       = 4'd7,
        ST_ERROR      = 4'd8
    } cnn_state_t;

    cnn_state_t state;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_READY;
            start_conv1 <= 1'b0;
            start_pool1 <= 1'b0;
            start_conv2 <= 1'b0;
            start_pool2 <= 1'b0;
            start_fc1 <= 1'b0;
            start_fc2 <= 1'b0;
            cnn_busy <= 1'b0;
            cnn_done <= 1'b0;
            status_code <= 8'h00;
        end else if (cnn_soft_reset) begin
            // Synchronous soft reset: return directly to READY
            state <= ST_READY;
            start_conv1 <= 1'b0;
            start_pool1 <= 1'b0;
            start_conv2 <= 1'b0;
            start_pool2 <= 1'b0;
            start_fc1 <= 1'b0;
            start_fc2 <= 1'b0;
            cnn_busy <= 1'b0;
            cnn_done <= 1'b0;
            status_code <= 8'h00;
        end else begin
            // Default pulse de-assertions
            start_conv1 <= 1'b0;
            start_pool1 <= 1'b0;
            start_conv2 <= 1'b0;
            start_pool2 <= 1'b0;
            start_fc1 <= 1'b0;
            start_fc2 <= 1'b0;

            case (state)
                ST_READY: begin
                    cnn_busy <= 1'b0;
                    cnn_done <= 1'b0;
                    status_code <= 8'h00; // READY
                    if (cnn_start) begin
                        cnn_busy <= 1'b1;
                        status_code <= 8'h01; // BUSY
                        start_conv1 <= 1'b1;
                        state <= ST_CONV1;
                    end
                end

                ST_CONV1: begin
                    cnn_busy <= 1'b1;
                    status_code <= 8'h01;
                    if (conv1_done) begin
                        start_pool1 <= 1'b1;
                        state <= ST_POOL1;
                    end
                end

                ST_POOL1: begin
                    cnn_busy <= 1'b1;
                    status_code <= 8'h01;
                    if (pool1_done) begin
                        start_conv2 <= 1'b1;
                        state <= ST_CONV2;
                    end
                end

                ST_CONV2: begin
                    cnn_busy <= 1'b1;
                    status_code <= 8'h01;
                    if (conv2_done) begin
                        start_pool2 <= 1'b1;
                        state <= ST_POOL2;
                    end
                end

                ST_POOL2: begin
                    cnn_busy <= 1'b1;
                    status_code <= 8'h01;
                    if (pool2_done) begin
                        start_fc1 <= 1'b1;
                        state <= ST_FC1;
                    end
                end

                ST_FC1: begin
                    cnn_busy <= 1'b1;
                    status_code <= 8'h01;
                    if (fc1_done) begin
                        start_fc2 <= 1'b1;
                        state <= ST_FC2;
                    end
                end

                ST_FC2: begin
                    cnn_busy <= 1'b1;
                    status_code <= 8'h01;
                    if (fc2_done) begin
                        cnn_busy <= 1'b0;
                        cnn_done <= 1'b1;
                        status_code <= 8'h02; // DONE
                        state <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    // PERSISTENT DONE STATE: Holds until soft reset or new start
                    cnn_busy <= 1'b0;
                    cnn_done <= 1'b1;
                    status_code <= 8'h02; // DONE
                    if (cnn_start) begin
                        cnn_busy <= 1'b1;
                        cnn_done <= 1'b0;
                        status_code <= 8'h01;
                        start_conv1 <= 1'b1;
                        state <= ST_CONV1;
                    end
                end

                ST_ERROR: begin
                    cnn_busy <= 1'b0;
                    cnn_done <= 1'b0;
                    status_code <= 8'hFF;
                end

                default: state <= ST_READY;
            endcase
        end
    end

endmodule
