"""
Generate Quartus-compatible Memory Initialization Files (.mif)
for both weights and biases from the quantized LeNet-5 model.

Files generated:
  - rom_weights_conv1.mif (WIDTH=8, DEPTH=200)
  - rom_weights_conv2.mif (WIDTH=8, DEPTH=4000: 3200 weights + 800 zeros)
  - rom_weights_fc1.mif   (WIDTH=8, DEPTH=8192)
  - rom_weights_fc2.mif   (WIDTH=8, DEPTH=320)
  - rom_bias_conv1.mif    (WIDTH=32, DEPTH=8)
  - rom_bias_conv2.mif    (WIDTH=32, DEPTH=16)
  - rom_bias_fc1.mif      (WIDTH=32, DEPTH=32)
  - rom_bias_fc2.mif      (WIDTH=32, DEPTH=10)
"""

import os
import numpy as np


def write_mif(filepath, values, width, depth, radix_addr="UNS", radix_data="HEX"):
    """
    Writes a formatted Altera/Intel Quartus MIF file.
    values: 1D array of integers
    width: bits per word (8 or 32)
    depth: number of addressable words
    """
    mask = (1 << width) - 1
    hex_chars = width // 4
    
    with open(filepath, "w") as f:
        f.write(f"WIDTH={width};\n")
        f.write(f"DEPTH={depth};\n")
        f.write(f"ADDRESS_RADIX={radix_addr};\n")
        f.write(f"DATA_RADIX={radix_data};\n\n")
        f.write("CONTENT BEGIN\n")
        
        for addr in range(depth):
            if addr < len(values):
                val = int(values[addr]) & mask
            else:
                val = 0
            hex_str = f"{val:0{hex_chars}X}"
            f.write(f"\t{addr}\t:\t{hex_str};\n")
            
        f.write("END;\n")
    print(f"  Generated {os.path.basename(filepath)}: WIDTH={width}, DEPTH={depth}, Active Entries={len(values)}")


def generate_all_mifs(quant_dir=None, out_dir=None):
    if quant_dir is None:
        quant_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quantized")
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mifs")
    os.makedirs(out_dir, exist_ok=True)
    
    print("=" * 60)
    print("Generating Quartus MIF Files from Quantized Parameters")
    print("=" * 60)
    
    # 1. Weights
    # Conv1: shape [8, 1, 5, 5] -> 200 weights
    w_conv1 = np.load(os.path.join(quant_dir, "w_conv1.npy")).flatten()
    write_mif(os.path.join(out_dir, "rom_weights_conv1.mif"), w_conv1, width=8, depth=200)
    
    # Conv2: shape [16, 8, 5, 5] -> 3200 weights.
    # Note: DEPTH=4000 matches existing rom_conv2.v wrapper (3200 weights + 800 zeros padding)
    w_conv2 = np.load(os.path.join(quant_dir, "w_conv2.npy")).flatten()
    write_mif(os.path.join(out_dir, "rom_weights_conv2.mif"), w_conv2, width=8, depth=4000)
    
    # FC1: shape [32, 256] -> 8192 weights
    w_fc1 = np.load(os.path.join(quant_dir, "w_fc1.npy")).flatten()
    write_mif(os.path.join(out_dir, "rom_weights_fc1.mif"), w_fc1, width=8, depth=8192)
    
    # FC2: shape [10, 32] -> 320 weights
    w_fc2 = np.load(os.path.join(quant_dir, "w_fc2.npy")).flatten()
    write_mif(os.path.join(out_dir, "rom_weights_fc2.mif"), w_fc2, width=8, depth=320)
    
    # 2. Biases (INT32)
    # Conv1: 8 biases
    b_conv1 = np.load(os.path.join(quant_dir, "b_conv1.npy")).flatten()
    write_mif(os.path.join(out_dir, "rom_bias_conv1.mif"), b_conv1, width=32, depth=8)
    
    # Conv2: 16 biases
    b_conv2 = np.load(os.path.join(quant_dir, "b_conv2.npy")).flatten()
    write_mif(os.path.join(out_dir, "rom_bias_conv2.mif"), b_conv2, width=32, depth=16)
    
    # FC1: 32 biases
    b_fc1 = np.load(os.path.join(quant_dir, "b_fc1.npy")).flatten()
    write_mif(os.path.join(out_dir, "rom_bias_fc1.mif"), b_fc1, width=32, depth=32)
    
    # FC2: 10 biases
    b_fc2 = np.load(os.path.join(quant_dir, "b_fc2.npy")).flatten()
    write_mif(os.path.join(out_dir, "rom_bias_fc2.mif"), b_fc2, width=32, depth=10)
    
    print("=" * 60)
    print(f"All MIF files successfully created in {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    generate_all_mifs()
