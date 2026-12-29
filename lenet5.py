"""
LeNet-5 Model Architecture for FPGA Implementation.

Architecture:
  INPUT: 28x28x1 signed INT8
  CONV1: 8 filters, 5x5 kernel, stride 1, padding 0 -> 24x24x8
  ACT1:  ReLU
  POOL1: 2x2 Max Pooling, stride 2 -> 12x12x8
  CONV2: 16 filters, 5x5 kernel, 8 input channels, stride 1, padding 0 -> 8x8x16
  ACT2:  ReLU
  POOL2: 2x2 Max Pooling, stride 2 -> 4x4x16
  FLAT:  4x4x16 = 256 values
  FC1:   256 -> 32
  ACT3:  ReLU
  FC2:   32 -> 10
  OUTPUT: 10 logits (signed INT8 at deployment)
"""

import torch
import torch.nn as nn


class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        # Conv1: 1 input channel, 8 output channels, 5x5 kernel, no padding
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=5, stride=1, padding=0, bias=True)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Conv2: 8 input channels, 16 output channels, 5x5 kernel, no padding
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=5, stride=1, padding=0, bias=True)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # FC1: 256 -> 32
        self.fc1 = nn.Linear(in_features=256, out_features=32, bias=True)
        self.relu3 = nn.ReLU()
        
        # FC2: 32 -> 10 (Raw logits, NO softmax)
        self.fc2 = nn.Linear(in_features=32, out_features=10, bias=True)

    def forward(self, x):
        # x: [B, 1, 28, 28]
        x = self.conv1(x)        # -> [B, 8, 24, 24]
        x = self.relu1(x)
        x = self.pool1(x)        # -> [B, 8, 12, 12]
        
        x = self.conv2(x)        # -> [B, 16, 8, 8]
        x = self.relu2(x)
        x = self.pool2(x)        # -> [B, 16, 4, 4]
        
        x = x.view(-1, 256)      # -> [B, 256] (CHW flatten: ch * 16 + r * 4 + c)
        x = self.fc1(x)          # -> [B, 32]
        x = self.relu3(x)
        
        logits = self.fc2(x)     # -> [B, 10]
        return logits
