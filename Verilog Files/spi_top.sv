// =============================================================================
// Module: spi_top
// Description: SPI Top-Level Module integrating Slave and Protocol Handler.
//              Fully obeys the immutable Pico communication contract.
// =============================================================================
`timescale 1ns / 1ps

module spi_top (
    input  logic       sys_clk,   // 50 MHz FPGA system clock
    input  logic       rst_n,     // Active-low asynchronous reset
    
    // Physical SPI Pins (connected to Pico)
    input  logic       sck,
    input  logic       mosi,
    input  logic       cs_n,
    output logic       miso,
    
    // Image RAM Interface (To ram_dp_image Port A)
    output logic [9:0] ram_write_addr,
    output logic signed [7:0] ram_write_data,
    output logic       ram_we,
    
    // CNN Control Interface
    output logic       cnn_start,
    output logic       cnn_soft_reset,
    output logic       image_valid,
    input  logic [7:0] cnn_status_code,
    input  logic signed [7:0] logits_in [0:9]
);

    // Internal wires between Slave and Protocol Handler
    logic [7:0] rx_data;
    logic       rx_byte_valid;
    logic       cs_active;
    logic       cs_rising_pulse;
    logic [7:0] tx_data;

    // 1. SPI Slave (Mode 0 Shift Register & CDC Synchronizers)
    spi_slave u_spi_slave (
        .sys_clk(sys_clk),
        .rst_n(rst_n),
        .sck(sck),
        .mosi(mosi),
        .cs_n(cs_n),
        .miso(miso),
        .rx_data(rx_data),
        .rx_byte_valid(rx_byte_valid),
        .cs_active(cs_active),
        .cs_rising_pulse(cs_rising_pulse),
        .tx_data(tx_data)
    );

    // 2. SPI Protocol Handler
    spi_protocol_handler u_protocol_handler (
        .sys_clk(sys_clk),
        .rst_n(rst_n),
        .rx_data(rx_data),
        .rx_byte_valid(rx_byte_valid),
        .cs_active(cs_active),
        .cs_rising_pulse(cs_rising_pulse),
        .tx_data(tx_data),
        .ram_write_addr(ram_write_addr),
        .ram_write_data(ram_write_data),
        .ram_we(ram_we),
        .cnn_start(cnn_start),
        .cnn_soft_reset(cnn_soft_reset),
        .cnn_status_code(cnn_status_code),
        .logits_in(logits_in),
        .image_valid(image_valid)
    );

endmodule