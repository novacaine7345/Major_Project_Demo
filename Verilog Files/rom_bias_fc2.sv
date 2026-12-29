// =============================================================================
// Module: rom_bias_fc2
// Description: Synchronous ROM storing 10 signed INT32 biases for FC2 layer.
//              Latency: 1 clock cycle.
// =============================================================================
`timescale 1ns / 1ps

module rom_bias_fc2 (
    input  logic        clock,
    input  logic [3:0]  address, // 0 to 9
    output logic signed [31:0] q
);

    (* ram_init_file = "rom_bias_fc2.mif" *) logic signed [31:0] mem [0:15];

    initial begin
        $readmemh("rom_bias_fc2.hex", mem);
    end

    always_ff @(posedge clock) begin
        q <= mem[address];
    end

endmodule
