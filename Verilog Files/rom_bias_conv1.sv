// =============================================================================
// Module: rom_bias_conv1
// Description: Synchronous ROM storing 8 signed INT32 biases for Conv1 layer.
//              Latency: 1 clock cycle.
// =============================================================================
`timescale 1ns / 1ps

module rom_bias_conv1 (
    input  logic        clock,
    input  logic [2:0]  address, // 0 to 7
    output logic signed [31:0] q
);

    (* ram_init_file = "rom_bias_conv1.mif" *) logic signed [31:0] mem [0:7];

    initial begin
        $readmemh("rom_bias_conv1.hex", mem);
    end

    always_ff @(posedge clock) begin
        q <= mem[address];
    end

endmodule
