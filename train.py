"""
Train LeNet-5 on MNIST dataset with CPU-friendly settings.
Reproducible, logs accuracy, and saves checkpoint.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from model.lenet5 import LeNet5


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_data_loaders(data_dir="./data", batch_size=128):
    # Transform: convert PIL [0, 255] to tensor in [0, 1], then scale to quantized INT8 range [0, 127] / 127.0
    # This ensures exact correspondence between float x in [0, 1] and signed int8 in [0, 127].
    transform = transforms.Compose([
        transforms.ToTensor(),  # [0.0, 1.0]
        # Quantize to 128 levels (0..127) / 127.0 for perfect hardware fidelity
        transforms.Lambda(lambda t: torch.round(t * 127.0) / 127.0)
    ])
    
    full_train = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    
    # Train / Val split (54,000 train / 6,000 val)
    train_size = 54000
    val_size = len(full_train) - train_size
    train_dataset, val_dataset = random_split(
        full_train, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def train(epochs=5, batch_size=128, lr=0.001, seed=42):
    set_seed(seed)
    print("=" * 60)
    print("LeNet-5 Training for Cyclone IV FPGA Deployment")
    print("=" * 60)
    print(f"Configuration: Seed={seed}, Epochs={epochs}, BatchSize={batch_size}, LR={lr}")
    
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    train_loader, val_loader, test_loader = get_data_loaders(data_dir=data_dir, batch_size=batch_size)
    
    model = LeNet5()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_acc = 0.0
    checkpoint_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(checkpoint_dir, "lenet5_mnist_best.pth")
    
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += images.size(0)
        
        train_loss = running_loss / train_total
        train_acc = 100.0 * train_correct / train_total
        
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        print(f"Epoch {epoch:2d}/{epochs:2d} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_acc': train_acc,
                'val_acc': val_acc,
                'seed': seed,
            }, best_checkpoint_path)
            print(f"  --> Saved new best checkpoint to {best_checkpoint_path} (Val Acc: {val_acc:.2f}%)")
            
    # Load best checkpoint and evaluate on test set
    checkpoint = torch.load(best_checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print("=" * 60)
    print(f"FINAL FLOATING-POINT RESULTS:")
    print(f"  Best Validation Accuracy: {checkpoint['val_acc']:.2f}% (Epoch {checkpoint['epoch']})")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print("=" * 60)
    
    # Save training report
    reports_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report_file = os.path.join(reports_dir, "training_report.txt")
    with open(report_file, "w") as f:
        f.write("LeNet-5 Training Report\n")
        f.write("========================\n")
        f.write(f"Dataset: MNIST (54k train, 6k val, 10k test)\n")
        f.write(f"Epochs: {epochs}, Batch Size: {batch_size}, LR: {lr}, Seed: {seed}\n")
        f.write(f"Best Val Acc: {checkpoint['val_acc']:.2f}%\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Acc: {test_acc:.2f}%\n")
    print(f"Saved training report to {report_file}")
    return test_acc


if __name__ == "__main__":
    train(epochs=5, batch_size=128, lr=0.001)
