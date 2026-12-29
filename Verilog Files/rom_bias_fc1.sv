// =============================================================================
// Module: rom_bias_fc1
// Description: Synchronous ROM storing 32 signed INT32 biases for FC1 layer.
//              Latency: 1 clock cycle.
// =============================================================================
`timescale 1ns / 1ps

module rom_bias_fc1 (
    input  logic        clock,
    input  logic [4:0]  address, // 0 to 31
    output logic signed [31:0] q
);

    (* ram_init_file = "rom_bias_fc1.mif" *) logic signed [31:0] mem [0:31];

    initial begin
        $readmemh("rom_bias_fc1.hex", mem);
    end

    always_ff @(posedge clock) begin
        q <= mem[address];
    end

endmodule
