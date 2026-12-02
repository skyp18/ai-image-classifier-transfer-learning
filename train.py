#!/usr/bin/env python
"""
Train a ResNet18 classifier on CIFAR-10 using transfer learning.
"""

import argparse
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import random_split, DataLoader
import torchvision.models as models_vis

# ──────────────────────────────────────────────────────────────────────
# Hyper‑parameters (can be overridden via CLI)
# ──────────────────────────────────────────────────────────────────────
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 0.001
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_SAVE_PATH = "best_resnet18_cifar10.pth"


# ──────────────────────────────────────────────────────────────────────
# 1. Data preparation
# ──────────────────────────────────────────────────────────────────────
def get_cifar10_dataloaders(
    data_dir: str = "./data",
    batch_size: int = 64,
    val_split: float = 0.2,
    seed: int = 42,
):
    """
    Returns train/val dataloaders for CIFAR-10.

    - Training set: standard augmentation + 80/20 train/val split
    - Validation set: held‑out from the training partition
    - Test set: separate, untouched (used only in evaluate.py)
    """
    # --- transforms ---
    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )

    # --- full training set (used for train+val) ---
    full_train = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )

    # --- train/val split ---
    n_train = len(full_train)
    n_val = int(val_split * n_train)
    n_train -= n_val
    train_set, val_set = random_split(
        full_train, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)

    # --- separate test loader (not touched during training) ---
    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)

    class_names = full_train.dataset.classes  # CIFAR-10 class list
    return train_loader, val_loader, test_loader, class_names


# ──────────────────────────────────────────────────────────────────────
# 2. Model setup (transfer learning)
# ──────────────────────────────────────────────────────────────────────
def build_model(num_classes: int, freeze_backbone: bool = True):
    """
    Build ResNet18 with a new final fully‑connected layer.
    - If freeze_backbone=True: freeze all conv weights, only train new FC.
    - If freeze_backbone=False: fine‑tune the whole network.
    """
    model = models.resnet18(weights=models_vis.ResNet18_Weights.IMAGENET1K_V1)

    # Replace the fully connected layer
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    if freeze_backbone:
        for param in model.conv1.parameters():
            param.requires_grad = False
        for param in model.bn1.parameters():
            param.requires_grad = False
        for param in model.layer1.parameters():
            param.requires_grad = False
        for param in model.layer2.parameters():
            param.requires_grad = False
        for param in model.layer3.parameters():
            param.requires_grad = False
        for param in model.layer4.parameters():
            param.requires_grad = False

    return model


# ──────────────────────────────────────────────────────────────────────
# 3. Training & validation loops
# ──────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


# ──────────────────────────────────────────────────────────────────────
# 4. Main training script
# ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train ResNet18 on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="number of epochs")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="batch size")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="learning rate")
    parser.add_argument(
        "--data-dir", type=str, default="./data", help="directory for CIFAR-10 data"
    )
    parser.add_argument(
        "--save-path", type=str, default=DEFAULT_SAVE_PATH, help="path to save best model"
    )
    parser.add_argument(
        "--no-freeze", action="store_true", help="fine-tune whole network (don't freeze backbone)"
    )
    args = parser.parse_args()

    device = torch.device(args.device if hasattr(args, "device") else DEFAULT_DEVICE)
    print(f"Using device: {device}")

    # Data
    train_loader, val_loader, test_loader, class_names = get_cifar10_dataloaders(
        data_dir=args.data_dir, batch_size=args.batch_size
    )
    num_classes = len(class_names)
    print(f"Classes: {class_names}")

    # Model
    model = build_model(num_classes=num_classes, freeze_backbone=not args.no_freeze)
    model = model.to(device)

    # Optimizer & loss
    # Only optimize parameters that require grad (i.e., the new FC head when frozen)
    params_to_optimize = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.SGD(
        params_to_optimize, lr=args.lr, momentum=0.9, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss()

    # Training loop
    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = eval_one_epoch(model, val_loader, criterion, device)

        epoch_time = time.time() - start_time

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
            f"Time: {epoch_time:.1f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.save_path)
            print(f"  -> Saved best model to {args.save_path} (val acc: {val_acc:.2f}%)")

    print(f"\n✅ Training complete. Best val accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {args.save_path}")

    # Run evaluation on test set using best model
    print("\n--- Evaluating on test set ---")
    evaluate_test(model, test_loader, criterion, device, class_names)


def evaluate_test(model, test_loader, criterion, device, class_names):
    """Run one evaluation epoch on the held-out test set."""
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    test_loss /= len(test_loader)
    test_acc = 100.0 * correct / total

    print(f"\n📊 Test Set Results:")
    print(f"  Accuracy: {test_acc:.2f}%")
    print(f"  Loss: {test_loss:.4f}")

    # Per-class accuracy
    print("\nPer-class accuracy:")
    for i, cls in enumerate(class_names):
        mask = [j == i for j in all_targets]
        n_correct = sum(1 for p, t in zip(all_preds, all_targets) if p == t and mask.count(True) > 0 and t == i)
        n_total = mask.count(True)
        if n_total > 0:
            print(f"  {cls:12s}: {100.0 * n_correct / n_total:.1f}% ({n_correct}/{n_total})")

    # Simple confusion matrix (text-based)
    print("\nConfusion matrix (rows: true, cols: pred):")
    cm = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(all_targets, all_preds):
        cm[t][p] += 1
    # Print header
    header = "      " + " ".join(f"{c:>5}" for c in class_names)
    print(header)
    for i, row in enumerate(cm):
        print(f"{class_names[i]:5s} " + " ".join(f"{c:>5}" for c in row))


if __name__ == "__main__":
    main()