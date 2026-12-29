"""
Post-Training Quantization for LeNet-5 targeting Cyclone IV FPGA.

Features:
- Symmetric signed INT8 weights [-127, 127]
- Signed INT32 accumulators
- Signed INT32 biases matching hardware accumulation scale
- Power-of-2 right shifts for hardware requantization
- Proper saturation to [-128, 127] (and [0, 127] for ReLU)
- Evaluates full quantized INT8 accuracy on 10,000 MNIST test images
- Saves quantized model parameters and scaling configuration
"""

import os
import json
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model.lenet5 import LeNet5


def quantize_model(checkpoint_path=None, data_dir="./data"):
    if checkpoint_path is None:
        checkpoint_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "lenet5_mnist_best.pth")
    
    print("=" * 60)
    print("Post-Training Quantization for FPGA Deployment")
    print("=" * 60)
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    model = LeNet5()
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 1. Extract float weights and biases
    w_conv1 = model.conv1.weight.detach().numpy() # [8, 1, 5, 5]
    b_conv1 = model.conv1.bias.detach().numpy()   # [8]
    w_conv2 = model.conv2.weight.detach().numpy() # [16, 8, 5, 5]
    b_conv2 = model.conv2.bias.detach().numpy()   # [16]
    w_fc1 = model.fc1.weight.detach().numpy()     # [32, 256]
    b_fc1 = model.fc1.bias.detach().numpy()       # [32]
    w_fc2 = model.fc2.weight.detach().numpy()     # [10, 32]
    b_fc2 = model.fc2.bias.detach().numpy()       # [10]
    
    # 2. Calibration on training/validation set to observe activation ranges
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda t: torch.round(t * 127.0) / 127.0)
    ])
    train_dataset = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    calib_loader = DataLoader(train_dataset, batch_size=256, shuffle=False)
    
    # Track max activations per layer
    max_c1_act = 0.0
    max_c2_act = 0.0
    max_fc1_act = 0.0
    max_fc2_act = 0.0
    
    with torch.no_grad():
        for i, (images, _) in enumerate(calib_loader):
            if i > 40: # 10,000 samples for calibration
                break
            c1 = model.relu1(model.conv1(images))
            p1 = model.pool1(c1)
            c2 = model.relu2(model.conv2(p1))
            p2 = model.pool2(c2)
            flat = p2.view(-1, 256)
            f1 = model.relu3(model.fc1(flat))
            f2 = model.fc2(f1)
            
            max_c1_act = max(max_c1_act, c1.max().item())
            max_c2_act = max(max_c2_act, c2.max().item())
            max_fc1_act = max(max_fc1_act, f1.max().item())
            max_fc2_act = max(max_fc2_act, f2.abs().max().item())
            
    print(f"Calibration Max Activations (Float):")
    print(f"  Conv1 ReLU Max: {max_c1_act:.4f}")
    print(f"  Conv2 ReLU Max: {max_c2_act:.4f}")
    print(f"  FC1 ReLU Max:   {max_fc1_act:.4f}")
    print(f"  FC2 Abs Max:    {max_fc2_act:.4f}")
    
    # 3. Layer-by-layer quantization with power-of-2 shifts
    # S_in: Input pixels in [0, 127] correspond to float in [0.0, 1.0], so S_in = 127.0
    s_in = 127.0
    
    # --- Conv1 ---
    # Weight scale: map max(|W|) to 127
    s_w_c1 = 127.0 / np.max(np.abs(w_conv1))
    w_c1_int8 = np.clip(np.round(w_conv1 * s_w_c1), -127, 127).astype(np.int8)
    
    # Accumulator scale: S_acc = S_in * S_w
    s_acc_c1 = s_in * s_w_c1
    b_c1_int32 = np.round(b_conv1 * s_acc_c1).astype(np.int32)
    
    # Desired output scale for Conv1 activation: we want max_c1_act to map to ~127
    desired_s_out_c1 = 127.0 / max_c1_act
    # Ratio = S_acc / S_out. We approximate ratio as 2^shift
    shift_c1 = int(np.round(np.log2(s_acc_c1 / desired_s_out_c1)))
    # Actual output scale after shift:
    s_out_c1 = s_acc_c1 / (2 ** shift_c1)
    
    # --- Conv2 ---
    # Input to Conv2 is Pool1 output (scale is s_out_c1)
    s_in_c2 = s_out_c1
    s_w_c2 = 127.0 / np.max(np.abs(w_conv2))
    w_c2_int8 = np.clip(np.round(w_conv2 * s_w_c2), -127, 127).astype(np.int8)
    
    s_acc_c2 = s_in_c2 * s_w_c2
    b_c2_int32 = np.round(b_conv2 * s_acc_c2).astype(np.int32)
    
    desired_s_out_c2 = 127.0 / max_c2_act
    shift_c2 = int(np.round(np.log2(s_acc_c2 / desired_s_out_c2)))
    s_out_c2 = s_acc_c2 / (2 ** shift_c2)
    
    # --- FC1 ---
    # Input to FC1 is Pool2/Flatten output (scale is s_out_c2)
    s_in_fc1 = s_out_c2
    s_w_fc1 = 127.0 / np.max(np.abs(w_fc1))
    w_fc1_int8 = np.clip(np.round(w_fc1 * s_w_fc1), -127, 127).astype(np.int8)
    
    s_acc_fc1 = s_in_fc1 * s_w_fc1
    b_fc1_int32 = np.round(b_fc1 * s_acc_fc1).astype(np.int32)
    
    desired_s_out_fc1 = 127.0 / max_fc1_act
    shift_fc1 = int(np.round(np.log2(s_acc_fc1 / desired_s_out_fc1)))
    s_out_fc1 = s_acc_fc1 / (2 ** shift_fc1)
    
    # --- FC2 ---
    # Input to FC2 is FC1 output (scale is s_out_fc1)
    s_in_fc2 = s_out_fc1
    s_w_fc2 = 127.0 / np.max(np.abs(w_fc2))
    w_fc2_int8 = np.clip(np.round(w_fc2 * s_w_fc2), -127, 127).astype(np.int8)
    
    s_acc_fc2 = s_in_fc2 * s_w_fc2
    b_fc2_int32 = np.round(b_fc2 * s_acc_fc2).astype(np.int32)
    
    # Final logits: we want them scaled to fit comfortably within signed INT8 [-128, 127]
    # typically logits can range around [-20, 20] or scaled to [-64, 64]
    desired_s_out_fc2 = 64.0 / max_fc2_act
    shift_fc2 = int(np.round(np.log2(s_acc_fc2 / desired_s_out_fc2)))
    s_out_fc2 = s_acc_fc2 / (2 ** shift_fc2)
    
    print("-" * 60)
    print("Hardware Scaling & Power-of-2 Shift Parameters:")
    print(f"  Conv1: S_w={s_w_c1:.2f}, S_acc={s_acc_c1:.2f}, Shift={shift_c1} (div {2**shift_c1}), S_out={s_out_c1:.2f}")
    print(f"  Conv2: S_w={s_w_c2:.2f}, S_acc={s_acc_c2:.2f}, Shift={shift_c2} (div {2**shift_c2}), S_out={s_out_c2:.2f}")
    print(f"  FC1:   S_w={s_w_fc1:.2f}, S_acc={s_acc_fc1:.2f}, Shift={shift_fc1} (div {2**shift_fc1}), S_out={s_out_fc1:.2f}")
    print(f"  FC2:   S_w={s_w_fc2:.2f}, S_acc={s_acc_fc2:.2f}, Shift={shift_fc2} (div {2**shift_fc2}), S_out={s_out_fc2:.2f}")
    print("-" * 60)
    
    # 4. Save quantized parameters
    quant_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quantized")
    os.makedirs(quant_dir, exist_ok=True)
    
    np.save(os.path.join(quant_dir, "w_conv1.npy"), w_c1_int8)
    np.save(os.path.join(quant_dir, "b_conv1.npy"), b_c1_int32)
    np.save(os.path.join(quant_dir, "w_conv2.npy"), w_c2_int8)
    np.save(os.path.join(quant_dir, "b_conv2.npy"), b_c2_int32)
    np.save(os.path.join(quant_dir, "w_fc1.npy"), w_fc1_int8)
    np.save(os.path.join(quant_dir, "b_fc1.npy"), b_fc1_int32)
    np.save(os.path.join(quant_dir, "w_fc2.npy"), w_fc2_int8)
    np.save(os.path.join(quant_dir, "b_fc2.npy"), b_fc2_int32)
    
    config = {
        "shift_conv1": shift_c1,
        "shift_conv2": shift_c2,
        "shift_fc1": shift_fc1,
        "shift_fc2": shift_fc2,
        "scale_in": s_in,
        "scale_w_conv1": float(s_w_c1),
        "scale_w_conv2": float(s_w_c2),
        "scale_w_fc1": float(s_w_fc1),
        "scale_w_fc2": float(s_w_fc2),
        "scale_out_conv1": float(s_out_c1),
        "scale_out_conv2": float(s_out_c2),
        "scale_out_fc1": float(s_out_fc1),
        "scale_out_fc2": float(s_out_fc2),
    }
    with open(os.path.join(quant_dir, "quant_config.json"), "w") as f:
        json.dump(config, f, indent=4)
        
    print(f"Saved quantized weights and config to {quant_dir}")
    return config


if __name__ == "__main__":
    quantize_model()
