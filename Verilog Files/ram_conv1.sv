// =============================================================================
// Module: ram_conv1
// Description: Dual-Port Feature Map RAM for Conv1 output (24x24x8 = 4608 bytes).
//              Port A: Write port (from Conv1 engine)
//              Port B: Read port (to Pool1 engine)
//              Synchronous read latency: 1 clock cycle.
// =============================================================================
`timescale 1ns / 1ps

module ram_conv1 (
    input  logic        clock,
    // Port A: Write
    input  logic [12:0] wraddress, // 0 to 4607
    input  logic signed [7:0] data,
    input  logic        wren,
    // Port B: Read
    input  logic [12:0] rdaddress, // 0 to 4607
    output logic signed [7:0] q
);

    logic signed [7:0] mem [0:4607];

    always_ff @(posedge clock) begin
        if (wren) begin
            mem[wraddress] <= data;
        end
        q <= mem[rdaddress];
    end

endmodule
