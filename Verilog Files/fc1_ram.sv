// =============================================================================
// Module: fc1_ram
// Description: Dual-port buffer storing 32 signed INT8 outputs of FC1 layer.
//              Port A: Write port (fc1_engine)
//              Port B: Read port (fc2_engine)
//              Synchronous read latency: 1 clock cycle.
// =============================================================================
`timescale 1ns / 1ps

module fc1_ram (
    input  logic        clock,
    // Port A: Write
    input  logic [4:0]  wraddress, // 0 to 31
    input  logic signed [7:0] data,
    input  logic        wren,
    // Port B: Read
    input  logic [4:0]  rdaddress, // 0 to 31
    output logic signed [7:0] q
);

    logic signed [7:0] mem [0:31];

    always_ff @(posedge clock) begin
        if (wren) begin
            mem[wraddress] <= data;
        end
        q <= mem[rdaddress];
    end

endmodule
