// =============================================================================
// Top-Level Module: top_system
// Target Device: Intel/Altera Cyclone IV E EP4CE6E22C8N
// Description: Complete, Real LeNet-5 FPGA CNN with Frozen Pico SPI Contract.
//              - Uses trained model weights from Quartus MIF files
//              - Hard signed INT8 arithmetic and INT32 accumulators
//              - Fully deterministic layer handshakes and explicit addressing
//              - Returns exactly 10 signed INT8 logits via SPI (CMD_GET_RESULT)
// =============================================================================
`timescale 1ns / 1ps

module top_system (
    // Physical Cyclone IV Clock and Active-Low Reset Pins
    input  logic sys_clk,   // 50 MHz On-Board Oscillator
    input  logic rst_n,     // Active-Low Hardware Reset Button
    
    // Physical SPI Pins (Connected to Raspberry Pi Pico)
    input  logic sck,       // SPI Clock (Mode 0)
    input  logic mosi,      // Master Out Slave In
    input  logic cs_n,      // Active-Low Chip Select
    output logic miso       // Master In Slave Out (Tri-stated when CS_N is HIGH)
);

    // =========================================================================
    // 1. SPI Interface Wires
    // =========================================================================
    logic [9:0]        spi_ram_wr_addr;
    logic signed [7:0] spi_ram_wr_data;
    logic              spi_ram_wren;

    logic              cnn_start;
    logic              cnn_soft_reset;
    logic              image_valid;
    logic              cnn_busy;
    logic              cnn_done;
    logic [7:0]        cnn_status_code;

    logic signed [7:0] logits_persistent [0:9];

    spi_top u_spi (
        .sys_clk(sys_clk),
        .rst_n(rst_n),
        .sck(sck),
        .mosi(mosi),
        .cs_n(cs_n),
        .miso(miso),
        .ram_write_addr(spi_ram_wr_addr),
        .ram_write_data(spi_ram_wr_data),
        .ram_we(spi_ram_wren),
        .cnn_start(cnn_start),
        .cnn_soft_reset(cnn_soft_reset),
        .image_valid(image_valid),
        .cnn_status_code(cnn_status_code),
        .logits_in(logits_persistent)
    );

    // =========================================================================
    // 2. Master CNN Controller (Sequencer)
    // =========================================================================
    logic start_conv1, conv1_done;
    logic start_pool1, pool1_done;
    logic start_conv2, conv2_done;
    logic start_pool2, pool2_done;
    logic start_fc1,   fc1_done;
    logic start_fc2,   fc2_done;

    cnn_controller u_controller (
        .clk(sys_clk),
        .rst_n(rst_n),
        .cnn_start(cnn_start),
        .cnn_soft_reset(cnn_soft_reset),
        .cnn_busy(cnn_busy),
        .cnn_done(cnn_done),
        .status_code(cnn_status_code),
        .start_conv1(start_conv1),
        .conv1_done(conv1_done),
        .start_pool1(start_pool1),
        .pool1_done(pool1_done),
        .start_conv2(start_conv2),
        .conv2_done(conv2_done),
        .start_pool2(start_pool2),
        .pool2_done(pool2_done),
        .start_fc1(start_fc1),
        .fc1_done(fc1_done),
        .start_fc2(start_fc2),
        .fc2_done(fc2_done)
    );

    // =========================================================================
    // 3. Image RAM (784 x 8-bit, 1024 depth)
    //    Port A: Written by SPI during CMD_SEND_IMAGE
    //    Port B: Read by Conv1 Engine
    // =========================================================================
    logic [9:0]        conv1_img_rd_addr;
    logic signed [7:0] conv1_img_rd_data;

    ram_dp_image u_image_ram (
        .clock(sys_clk),
        // Port A (Write)
        .wraddress(spi_ram_wr_addr),
        .data(spi_ram_wr_data),
        .wren(spi_ram_wren),
        // Port B (Read)
        .rdaddress(conv1_img_rd_addr),
        .q(conv1_img_rd_data)
    );

    // =========================================================================
    // 4. Conv1 Engine, Weights, Biases & Feature Map RAM (4608 bytes)
    // =========================================================================
    logic [7:0]         conv1_weight_addr;
    logic signed [7:0]  conv1_weight_data;
    logic [2:0]         conv1_bias_addr;
    logic signed [31:0] conv1_bias_data;

    logic [12:0]        conv1_wr_addr;
    logic signed [7:0]  conv1_wr_data;
    logic               conv1_wr_en;

    logic [12:0]        pool1_conv1_rd_addr;
    logic signed [7:0]  pool1_conv1_rd_data;

    rom_conv1 u_rom_conv1 (
        .clock(sys_clk),
        .address(conv1_weight_addr),
        .q(conv1_weight_data)
    );

    rom_bias_conv1 u_rom_bias_conv1 (
        .clock(sys_clk),
        .address(conv1_bias_addr),
        .q(conv1_bias_data)
    );

    conv1_engine u_conv1 (
        .clk(sys_clk),
        .rst_n(rst_n),
        .start(start_conv1),
        .busy(),
        .done(conv1_done),
        .img_rd_addr(conv1_img_rd_addr),
        .img_rd_data(conv1_img_rd_data),
        .weight_rd_addr(conv1_weight_addr),
        .weight_rd_data(conv1_weight_data),
        .bias_rd_addr(conv1_bias_addr),
        .bias_rd_data(conv1_bias_data),
        .conv1_wr_addr(conv1_wr_addr),
        .conv1_wr_data(conv1_wr_data),
        .conv1_wr_en(conv1_wr_en)
    );

    ram_conv1 u_ram_conv1 (
        .clock(sys_clk),
        .wraddress(conv1_wr_addr),
        .data(conv1_wr_data),
        .wren(conv1_wr_en),
        .rdaddress(pool1_conv1_rd_addr),
        .q(pool1_conv1_rd_data)
    );

    // =========================================================================
    // 5. Pool1 Engine & Feature Map RAM (1152 bytes)
    // =========================================================================
    logic [10:0]        pool1_wr_addr;
    logic signed [7:0]  pool1_wr_data;
    logic               pool1_wr_en;

    logic [10:0]        conv2_pool1_rd_addr;
    logic signed [7:0]  conv2_pool1_rd_data;

    pool1_engine u_pool1 (
        .clk(sys_clk),
        .rst_n(rst_n),
        .start(start_pool1),
        .busy(),
        .done(pool1_done),
        .conv1_rd_addr(pool1_conv1_rd_addr),
        .conv1_rd_data(pool1_conv1_rd_data),
        .pool1_wr_addr(pool1_wr_addr),
        .pool1_wr_data(pool1_wr_data),
        .pool1_wr_en(pool1_wr_en)
    );

    ram_dp_pingpong u_ram_pool1 (
        .clock(sys_clk),
        // Port A (Write)
        .wraddress(pool1_wr_addr),
        .data(pool1_wr_data),
        .wren(pool1_wr_en),
        // Port B (Read)
        .rdaddress(conv2_pool1_rd_addr),
        .q(conv2_pool1_rd_data)
    );

    // =========================================================================
    // 6. Conv2 Engine, Weights, Biases & Feature Map RAM (1024 bytes)
    // =========================================================================
    logic [11:0]        conv2_weight_addr;
    logic signed [7:0]  conv2_weight_data;
    logic [3:0]         conv2_bias_addr;
    logic signed [31:0] conv2_bias_data;

    logic [9:0]         conv2_wr_addr;
    logic signed [7:0]  conv2_wr_data;
    logic               conv2_wr_en;

    logic [9:0]         pool2_conv2_rd_addr;
    logic signed [7:0]  pool2_conv2_rd_data;

    rom_conv2 u_rom_conv2 (
        .clock(sys_clk),
        .address(conv2_weight_addr),
        .q(conv2_weight_data)
    );

    rom_bias_conv2 u_rom_bias_conv2 (
        .clock(sys_clk),
        .address(conv2_bias_addr),
        .q(conv2_bias_data)
    );

    conv2_engine u_conv2 (
        .clk(sys_clk),
        .rst_n(rst_n),
        .start(start_conv2),
        .busy(),
        .done(conv2_done),
        .pool1_rd_addr(conv2_pool1_rd_addr),
        .pool1_rd_data(conv2_pool1_rd_data),
        .weight_rd_addr(conv2_weight_addr),
        .weight_rd_data(conv2_weight_data),
        .bias_rd_addr(conv2_bias_addr),
        .bias_rd_data(conv2_bias_data),
        .conv2_wr_addr(conv2_wr_addr),
        .conv2_wr_data(conv2_wr_data),
        .conv2_wr_en(conv2_wr_en)
    );

    ram_conv2 u_ram_conv2 (
        .clock(sys_clk),
        .wraddress(conv2_wr_addr),
        .data(conv2_wr_data),
        .wren(conv2_wr_en),
        .rdaddress(pool2_conv2_rd_addr),
        .q(pool2_conv2_rd_data)
    );

    // =========================================================================
    // 7. Pool2 Engine & Flatten RAM (256 bytes)
    // =========================================================================
    logic [7:0]         flat_wr_addr;
    logic signed [7:0]  flat_wr_data;
    logic               flat_wr_en;

    logic [7:0]         fc1_flat_rd_addr;
    logic signed [7:0]  fc1_flat_rd_data;

    pool2_engine u_pool2 (
        .clk(sys_clk),
        .rst_n(rst_n),
        .start(start_pool2),
        .busy(),
        .done(pool2_done),
        .conv2_rd_addr(pool2_conv2_rd_addr),
        .conv2_rd_data(pool2_conv2_rd_data),
        .flat_wr_addr(flat_wr_addr),
        .flat_wr_data(flat_wr_data),
        .flat_wr_en(flat_wr_en)
    );

    ram_sp_flatten u_ram_flat (
        .clock(sys_clk),
        // Port A (Write)
        .wraddress(flat_wr_addr),
        .data(flat_wr_data),
        .wren(flat_wr_en),
        // Port B (Read)
        .rdaddress(fc1_flat_rd_addr),
        .q(fc1_flat_rd_data)
    );

    // =========================================================================
    // 8. FC1 Engine, Weights, Biases & Buffer RAM (32 bytes)
    // =========================================================================
    logic [12:0]        fc1_weight_addr;
    logic signed [7:0]  fc1_weight_data;
    logic [4:0]         fc1_bias_addr;
    logic signed [31:0] fc1_bias_data;

    logic [4:0]         fc1_wr_addr;
    logic signed [7:0]  fc1_wr_data;
    logic               fc1_wr_en;

    logic [4:0]         fc2_fc1_rd_addr;
    logic signed [7:0]  fc2_fc1_rd_data;

    rom_fc1 u_rom_fc1 (
        .clock(sys_clk),
        .address(fc1_weight_addr),
        .q(fc1_weight_data)
    );

    rom_bias_fc1 u_rom_bias_fc1 (
        .clock(sys_clk),
        .address(fc1_bias_addr),
        .q(fc1_bias_data)
    );

    fc1_engine u_fc1 (
        .clk(sys_clk),
        .rst_n(rst_n),
        .start(start_fc1),
        .busy(),
        .done(fc1_done),
        .flat_rd_addr(fc1_flat_rd_addr),
        .flat_rd_data(fc1_flat_rd_data),
        .weight_rd_addr(fc1_weight_addr),
        .weight_rd_data(fc1_weight_data),
        .bias_rd_addr(fc1_bias_addr),
        .bias_rd_data(fc1_bias_data),
        .fc1_wr_addr(fc1_wr_addr),
        .fc1_wr_data(fc1_wr_data),
        .fc1_wr_en(fc1_wr_en)
    );

    fc1_ram u_fc1_ram (
        .clock(sys_clk),
        .wraddress(fc1_wr_addr),
        .data(fc1_wr_data),
        .wren(fc1_wr_en),
        .rdaddress(fc2_fc1_rd_addr),
        .q(fc2_fc1_rd_data)
    );

    // =========================================================================
    // 9. FC2 Engine, Weights, Biases & Final Persistent Logits
    // =========================================================================
    logic [8:0]         fc2_weight_addr;
    logic signed [7:0]  fc2_weight_data;
    logic [3:0]         fc2_bias_addr;
    logic signed [31:0] fc2_bias_data;
    logic signed [7:0]  fc2_logits_out [0:9];

    rom_fc2 u_rom_fc2 (
        .clock(sys_clk),
        .address(fc2_weight_addr),
        .q(fc2_weight_data)
    );

    rom_bias_fc2 u_rom_bias_fc2 (
        .clock(sys_clk),
        .address(fc2_bias_addr),
        .q(fc2_bias_data)
    );

    fc2_engine u_fc2 (
        .clk(sys_clk),
        .rst_n(rst_n),
        .start(start_fc2),
        .busy(),
        .done(fc2_done),
        .fc1_rd_addr(fc2_fc1_rd_addr),
        .fc1_rd_data(fc2_fc1_rd_data),
        .weight_rd_addr(fc2_weight_addr),
        .weight_rd_data(fc2_weight_data),
        .bias_rd_addr(fc2_bias_addr),
        .bias_rd_data(fc2_bias_data),
        .logits_out(fc2_logits_out)
    );

    // Latch logits into persistent registers when FC2 completes
    always_ff @(posedge sys_clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 10; i++) logits_persistent[i] <= 8'sd0;
        end else if (cnn_soft_reset) begin
            for (int i = 0; i < 10; i++) logits_persistent[i] <= 8'sd0;
        end else if (fc2_done) begin
            for (int i = 0; i < 10; i++) logits_persistent[i] <= fc2_logits_out[i];
        end
    end

endmodule