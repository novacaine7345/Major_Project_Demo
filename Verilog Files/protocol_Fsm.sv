// =============================================================================
// Module: spi_protocol_handler (protocol_Fsm.sv)
// Description: Immutable SPI Communication Contract with Pico.
//              Opcodes:
//                0x01: CMD_SEND_IMAGE (784 signed INT8 pixels, row-major)
//                0x02: CMD_START      (Trigger inference if image is valid)
//                0x03: CMD_GET_RESULT (Returns exactly 10 signed INT8 logits)
//                0x04: CMD_GET_STATUS (Returns status: 0x00, 0x01, 0x02, 0xFF)
//                0x05: CMD_RESET      (Soft reset to READY)
// =============================================================================
`timescale 1ns / 1ps

module spi_protocol_handler (
    input  logic       sys_clk,
    input  logic       rst_n,
    
    // Interface to SPI Slave
    input  logic [7:0] rx_data,
    input  logic       rx_byte_valid,
    input  logic       cs_active,
    input  logic       cs_rising_pulse,
    output logic [7:0] tx_data,
    
    // Interface to Image RAM (ram_dp_image)
    output logic [9:0] ram_write_addr,
    output logic signed [7:0] ram_write_data,
    output logic       ram_we,
    
    // Interface to CNN Controller & Datapath
    output logic       cnn_start,
    output logic       cnn_soft_reset,
    input  logic [7:0] cnn_status_code,   // 0x00=READY, 0x01=BUSY, 0x02=DONE, 0xFF=ERROR
    input  logic signed [7:0] logits_in [0:9], // 10 signed INT8 logits
    output logic       image_valid
);

    // Command Opcodes
    localparam logic [7:0] CMD_SEND_IMAGE = 8'h01;
    localparam logic [7:0] CMD_START      = 8'h02;
    localparam logic [7:0] CMD_GET_RESULT = 8'h03;
    localparam logic [7:0] CMD_GET_STATUS = 8'h04;
    localparam logic [7:0] CMD_RESET      = 8'h05;

    typedef enum logic [2:0] {
        IDLE,
        RECV_IMAGE,
        SEND_RESULT,
        WAIT_CS_HIGH
    } state_t;

    state_t state;

    logic [9:0] pixel_cnt; // 0 to 783
    logic [3:0] logit_idx; // 0 to 9

    always_ff @(posedge sys_clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            pixel_cnt <= 10'd0;
            logit_idx <= 4'd0;
            ram_write_addr <= 10'd0;
            ram_write_data <= 8'sd0;
            ram_we <= 1'b0;
            cnn_start <= 1'b0;
            cnn_soft_reset <= 1'b0;
            tx_data <= 8'h00;
            image_valid <= 1'b0;
        end else begin
            ram_we <= 1'b0;         // Default deassert
            cnn_start <= 1'b0;      // Default pulse deassert
            cnn_soft_reset <= 1'b0; // Default pulse deassert

            // When CS rises (transaction ends), return to IDLE
            if (cs_rising_pulse) begin
                state <= IDLE;
            end else if (rx_byte_valid) begin
                case (state)
                    IDLE: begin
                        case (rx_data)
                            CMD_SEND_IMAGE: begin
                                state <= RECV_IMAGE;
                                pixel_cnt <= 10'd0;
                            end

                            CMD_START: begin
                                if (image_valid) begin
                                    cnn_start <= 1'b1; // Trigger inference
                                end
                                state <= WAIT_CS_HIGH;
                            end

                            CMD_GET_STATUS: begin
                                // Load status byte for the next dummy clock byte
                                tx_data <= cnn_status_code;
                                state <= WAIT_CS_HIGH;
                            end

                            CMD_GET_RESULT: begin
                                // Load class 0 logit for the 1st dummy byte
                                tx_data <= logits_in[0];
                                logit_idx <= 4'd1;
                                state <= SEND_RESULT;
                            end

                            CMD_RESET: begin
                                cnn_soft_reset <= 1'b1;
                                image_valid <= 1'b0;
                                state <= WAIT_CS_HIGH;
                            end

                            default: begin
                                tx_data <= 8'hFF; // Reserved / unknown command
                                state <= WAIT_CS_HIGH;
                            end
                        endcase
                    end

                    RECV_IMAGE: begin
                        // Store signed INT8 pixel into image RAM
                        ram_write_addr <= pixel_cnt;
                        ram_write_data <= rx_data;
                        ram_we <= 1'b1;

                        if (pixel_cnt == 10'd783) begin
                            image_valid <= 1'b1; // Full 28x28 image received
                            state <= WAIT_CS_HIGH;
                        end else begin
                            pixel_cnt <= pixel_cnt + 1'b1;
                        end
                    end

                    SEND_RESULT: begin
                        // Provide logits_in[1..9] on each subsequent dummy byte
                        if (logit_idx <= 4'd9) begin
                            tx_data <= logits_in[logit_idx];
                            logit_idx <= logit_idx + 1'b1;
                        end else begin
                            tx_data <= 8'h00; // Extra dummy bytes return 0
                        end
                    end

                    WAIT_CS_HIGH: begin
                        // Stay here until CS rises
                    end
                endcase
            end
        end
    end

endmodule