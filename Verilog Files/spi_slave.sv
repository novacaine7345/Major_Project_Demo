// =============================================================================
// Module: spi_slave
// Description: SPI Mode 0 (CPOL=0, CPHA=0) Slave with CDC Synchronizers.
//              Synchronizes physical SPI lines into the 50 MHz FPGA system clock domain.
//              Handles byte transfers, framing, and MISO tri-stating.
// =============================================================================
`timescale 1ns / 1ps

module spi_slave (
    input  logic       sys_clk,   // 50 MHz FPGA system clock
    input  logic       rst_n,     // Active-low asynchronous reset
    
    // Physical SPI Pins (from / to Pico)
    input  logic       sck,
    input  logic       mosi,
    input  logic       cs_n,
    output logic       miso,
    
    // Internal Interface to Protocol Handler
    output logic [7:0] rx_data,
    output logic       rx_byte_valid,
    output logic       cs_active,
    output logic       cs_rising_pulse,
    input  logic [7:0] tx_data
);

    // 1. Synchronizers for CDC
    logic [2:0] sck_sync;
    logic [2:0] cs_n_sync;
    logic [1:0] mosi_sync;

    always_ff @(posedge sys_clk or negedge rst_n) begin
        if (!rst_n) begin
            sck_sync  <= 3'b000;
            cs_n_sync <= 3'b111;
            mosi_sync <= 2'b00;
        end else begin
            sck_sync  <= {sck_sync[1:0], sck};
            cs_n_sync <= {cs_n_sync[1:0], cs_n};
            mosi_sync <= {mosi_sync[0], mosi};
        end
    end

    // Edge detectors
    wire sck_rising  = (sck_sync[2:1] == 2'b01);
    wire sck_falling = (sck_sync[2:1] == 2'b10);
    wire cs_low      = ~cs_n_sync[1];
    wire cs_falling  = (cs_n_sync[2:1] == 2'b10);
    wire cs_rising   = (cs_n_sync[2:1] == 2'b01);

    assign cs_active = cs_low;
    assign cs_rising_pulse = cs_rising;

    // 2. Shift registers
    logic [2:0] bit_cnt;
    logic [7:0] rx_shift;
    logic [7:0] tx_shift;
    logic [7:0] tx_holding;

    // Latch incoming tx_data whenever updated
    always_ff @(posedge sys_clk or negedge rst_n) begin
        if (!rst_n) begin
            tx_holding <= 8'h00;
        end else begin
            tx_holding <= tx_data;
        end
    end

    always_ff @(posedge sys_clk or negedge rst_n) begin
        if (!rst_n) begin
            bit_cnt <= 3'd0;
            rx_shift <= 8'h00;
            tx_shift <= 8'h00;
            rx_data <= 8'h00;
            rx_byte_valid <= 1'b0;
        end else begin
            rx_byte_valid <= 1'b0; // Default pulse low

            if (cs_falling) begin
                bit_cnt <= 3'd0;
                tx_shift <= tx_holding;
            end else if (!cs_low) begin
                bit_cnt <= 3'd0;
            end else begin
                // Sample MOSI on SCK rising edge
                if (sck_rising) begin
                    rx_shift <= {rx_shift[6:0], mosi_sync[1]};
                    bit_cnt <= bit_cnt + 1'b1;

                    if (bit_cnt == 3'd7) begin
                        rx_data <= {rx_shift[6:0], mosi_sync[1]};
                        rx_byte_valid <= 1'b1; // Trigger protocol handler
                    end
                end

                // Shift MISO on SCK falling edge
                if (sck_falling) begin
                    if (bit_cnt == 3'd0) begin
                        tx_shift <= tx_holding; // Load next byte
                    end else begin
                        tx_shift <= {tx_shift[6:0], 1'b0};
                    end
                end
            end
        end
    end

    // Drive MISO (Tri-state when CS_N is HIGH)
    assign miso = cs_low ? tx_shift[7] : 1'bz;

endmodule