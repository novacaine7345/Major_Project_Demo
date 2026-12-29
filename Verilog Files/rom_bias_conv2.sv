// =============================================================================
// Module: rom_bias_conv2
// Description: Synchronous ROM storing 16 signed INT32 biases for Conv2 layer.
//              Latency: 1 clock cycle.
// =============================================================================
`timescale 1ns / 1ps

module rom_bias_conv2 (
    input  logic        clock,
    input  logic [3:0]  address, // 0 to 15
    output logic signed [31:0] q
);

    (* ram_init_file = "rom_bias_conv2.mif" *) logic signed [31:0] mem [0:15];

    initial begin
        $readmemh("rom_bias_conv2.hex", mem);
    end

    always_ff @(posedge clock) begin
        q <= mem[address];
    end

endmodule
