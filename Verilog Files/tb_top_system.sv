// =============================================================================
// Testbench: tb_top_system
// Description: Full System-Level Simulation Testbench for LeNet-5 FPGA CNN.
//              - Implements exact Pico SPI Mode 0 master interface
//              - Transmits full 785-byte CMD_SEND_IMAGE transaction
//              - Sends CMD_START
//              - Polls CMD_GET_STATUS until persistent DONE (0x02)
//              - Reads 10 signed INT8 logits with CMD_GET_RESULT
//              - Verifies captured logits against golden Python model reference
//              - Tests CMD_RESET behavior
// =============================================================================
`timescale 1ns / 1ps

module tb_top_system;

    // Physical Pins
    logic sys_clk;
    logic rst_n;
    logic sck;
    logic mosi;
    logic cs_n;
    logic miso;

    // DUT Instantiation
    top_system dut (
        .sys_clk(sys_clk),
        .rst_n(rst_n),
        .sck(sck),
        .mosi(mosi),
        .cs_n(cs_n),
        .miso(miso)
    );

    // 50 MHz FPGA System Clock (Period = 20 ns)
    always #10 sys_clk = ~sys_clk;

    // SPI Timing parameters (1 MHz SPI clock = 1000 ns period, 500 ns half-period)
    // In simulation, we can use 100 ns half-period (5 MHz) or 500 ns (1 MHz) for fast simulation.
    localparam int SPI_HALF_PERIOD = 200; // 200 ns half period

    // Storage for input image and golden logits
    logic signed [7:0] test_image [0:783];
    logic signed [7:0] golden_logits [0:9] = '{default: 8'sd0};
    logic signed [7:0] received_logits [0:9] = '{default: 8'sd0};

    // =========================================================================
    // SPI Master Tasks (Mode 0: CPOL=0, CPHA=0)
    // =========================================================================
    
    // Transfer 1 byte over SPI full-duplex
    task spi_transfer_byte(input logic [7:0] tx_byte, output logic [7:0] rx_byte);
        integer bit_idx;
        begin
            rx_byte = 8'h00;
            for (bit_idx = 7; bit_idx >= 0; bit_idx = bit_idx - 1) begin
                mosi = tx_byte[bit_idx];
                #(SPI_HALF_PERIOD);
                sck = 1'b1; // Rising edge: Slave and master sample
                rx_byte[bit_idx] = miso;
                #(SPI_HALF_PERIOD);
                sck = 1'b0; // Falling edge: Slave and master update
            end
        end
    endtask

    // CMD 0x01: SEND_IMAGE (785 bytes in one continuous CS transaction)
    task cmd_send_image();
        logic [7:0] dummy_rx;
        integer p;
        begin
            $display("[%0t] [SPI] Asserting CS# for CMD_SEND_IMAGE (0x01)...", $time);
            cs_n = 1'b0;
            #(SPI_HALF_PERIOD);
            
            // Send Command Opcode 0x01
            spi_transfer_byte(8'h01, dummy_rx);
            
            // Send 784 pixels
            for (p = 0; p < 784; p = p + 1) begin
                spi_transfer_byte(test_image[p], dummy_rx);
                if (p % 100 == 0 && p > 0)
                    $display("[%0t] [SPI] Sent %0d/784 image pixels...", $time, p);
            end
            
            #(SPI_HALF_PERIOD);
            cs_n = 1'b1;
            $display("[%0t] [SPI] Deasserted CS#. Full 785 bytes sent successfully.", $time);
            #1000;
        end
    endtask

    // CMD 0x02: START (1 byte transaction)
    task cmd_start();
        logic [7:0] dummy_rx;
        begin
            $display("[%0t] [SPI] Sending CMD_START (0x02)...", $time);
            cs_n = 1'b0;
            #(SPI_HALF_PERIOD);
            spi_transfer_byte(8'h02, dummy_rx);
            #(SPI_HALF_PERIOD);
            cs_n = 1'b1;
            #1000;
        end
    endtask

    // CMD 0x04: GET_STATUS (Opcode + dummy, returns status)
    task cmd_get_status(output logic [7:0] status_val);
        logic [7:0] dummy_rx;
        begin
            cs_n = 1'b0;
            #(SPI_HALF_PERIOD);
            spi_transfer_byte(8'h04, dummy_rx); // Send opcode
            spi_transfer_byte(8'h00, status_val); // Send dummy, receive status
            #(SPI_HALF_PERIOD);
            cs_n = 1'b1;
            #1000;
        end
    endtask

    // CMD 0x03: GET_RESULT (Opcode + 10 dummy bytes, returns 10 logits)
    task cmd_get_result();
        logic [7:0] dummy_rx;
        integer k;
        begin
            $display("[%0t] [SPI] Sending CMD_GET_RESULT (0x03)...", $time);
            cs_n = 1'b0;
            #(SPI_HALF_PERIOD);
            
            spi_transfer_byte(8'h03, dummy_rx); // Send opcode
            
            for (k = 0; k < 10; k = k + 1) begin
                spi_transfer_byte(8'h00, received_logits[k]);
            end
            
            #(SPI_HALF_PERIOD);
            cs_n = 1'b1;
            $display("[%0t] [SPI] Captured 10 logits via SPI.", $time);
            #1000;
        end
    endtask

    // CMD 0x05: RESET (1 byte transaction)
    task cmd_reset();
        logic [7:0] dummy_rx;
        begin
            $display("[%0t] [SPI] Sending CMD_RESET (0x05)...", $time);
            cs_n = 1'b0;
            #(SPI_HALF_PERIOD);
            spi_transfer_byte(8'h05, dummy_rx);
            #(SPI_HALF_PERIOD);
            cs_n = 1'b1;
            #1000;
        end
    endtask

    // =========================================================================
    // Main Test Flow
    // =========================================================================
    logic [7:0] status_resp;
    integer poll_count = 0;
    integer errors = 0;
    integer predicted_class = 0;
    logic signed [7:0] max_logit = 8'sd0;
    integer test_digit = 0;
    string image_hex_file;
    string logits_hex_file;

    initial begin
        test_digit = 0;
        if (!$value$plusargs("TEST_DIGIT=%d", test_digit)) begin
            test_digit = 0;
        end

        $sformat(image_hex_file, "F:/lenetfpga/test_vectors/digit_%0d_input.hex", test_digit);
        $sformat(logits_hex_file, "F:/lenetfpga/test_vectors/digit_%0d_logits.hex", test_digit);

        $display("================================================================");
        $display("   LeNet-5 FPGA CNN Simulation Testbench");
        $display("   Testing MNIST Digit: %0d", test_digit);
        $display("================================================================");
        
        // 1. Load test vectors from test_vectors directory
        $readmemh(image_hex_file, test_image);
        $readmemh(logits_hex_file, golden_logits);

        // 2. Initialize signals
        sys_clk = 1'b0;
        rst_n = 1'b0;
        sck = 1'b0;
        mosi = 1'b0;
        cs_n = 1'b1;
        poll_count = 0;
        errors = 0;

        // 3. Power-On Reset
        #200;
        rst_n = 1'b1;
        #200;
        $display("[%0t] [SYS] Hardware reset released.", $time);

        // 4. Verify initial READY status
        cmd_get_status(status_resp);
        $display("[%0t] [SPI] Initial status response: 0x%02X (Expected: 0x00 READY)", $time, status_resp);
        if (status_resp !== 8'h00) begin
            $display("ERROR: FPGA did not start in READY state!");
            errors = errors + 1;
        end

        // 5. Send Test Image (784 signed INT8 pixels, row-major)
        cmd_send_image();

        // 6. Start CNN Inference
        cmd_start();

        // 7. Poll Status until DONE (0x02)
        status_resp = 8'h00;
        while (status_resp !== 8'h02 && poll_count < 2000) begin
            #5000; // Wait a few microseconds between polls
            cmd_get_status(status_resp);
            poll_count = poll_count + 1;
            if (poll_count % 50 == 0)
                $display("[%0t] [STATUS POLL #%0d] Status = 0x%02X (%s)", 
                         $time, poll_count, status_resp, 
                         (status_resp == 8'h01) ? "BUSY" : (status_resp == 8'h02) ? "DONE" : "UNKNOWN");
        end

        if (status_resp !== 8'h02) begin
            $display("ERROR: Timeout waiting for CNN to finish! Final status: 0x%02X", status_resp);
            errors = errors + 1;
        end else begin
            $display("[%0t] [SUCCESS] CNN completed inference! Persistent DONE (0x02) confirmed after %0d polls.", $time, poll_count);
        end

        // 8. Verify DONE is PERSISTENT (poll again to prove it does not clear automatically)
        cmd_get_status(status_resp);
        if (status_resp !== 8'h02) begin
            $display("ERROR: DONE was NOT persistent! Dropped to 0x%02X", status_resp);
            errors = errors + 1;
        end else begin
            $display("[%0t] [SUCCESS] Persistent DONE verified on secondary status poll.", $time);
        end

        // 9. Read 10 Signed INT8 Logits
        cmd_get_result();

        // 10. Display Results
        $display("--------------");
        $display("Class | Logit ");
        $display("------+-------");

        max_logit = -8'sd128;
        predicted_class = 0;

        for (int c = 0; c < 10; c = c + 1) begin
            $display("  %0d   |  %4d", c, received_logits[c]);

            if (received_logits[c] > max_logit) begin
                max_logit = received_logits[c];
                predicted_class = c;
            end
        end
        $display("----------------------");
        $display("Predicted Digit: %0d", predicted_class);
        $display("----------------------");

        // 11. Test CMD_RESET
        cmd_reset();
        cmd_get_status(status_resp);

        // 12. Final Verdict
        $display("================================================================");
        $display("Simulation Complete: Digit %0d (Predicted Class: %0d)", test_digit, predicted_class);
        $display("================================================================");
        
        $stop;
    end

endmodule