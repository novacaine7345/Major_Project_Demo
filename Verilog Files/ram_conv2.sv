// =============================================================================
// Module: ram_conv2
// Description: Dual-Port Feature Map RAM for Conv2 output (8x8x16 = 1024 bytes).
//              Port A: Write port (from Conv2 engine)
//              Port B: Read port (to Pool2 engine)
//              Synchronous read latency: 1 clock cycle.
// =============================================================================
`timescale 1ns / 1ps

module ram_conv2 (
    input  logic        clock,
    // Port A: Write
    input  logic [9:0]  wraddress, // 0 to 1023
    input  logic signed [7:0] data,
    input  logic        wren,
    // Port B: Read
    input  logic [9:0]  rdaddress, // 0 to 1023
    output logic signed [7:0] q
);

    logic signed [7:0] mem [0:1023];

    always_ff @(posedge clock) begin
        if (wren) begin
            mem[wraddress] <= data;
        end
        q <= mem[rdaddress];
    end

endmodule
